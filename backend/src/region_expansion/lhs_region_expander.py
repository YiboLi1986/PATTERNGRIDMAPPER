import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Callable, Dict, Optional, Sequence, Set, List

Region = Set[Any]          # region is a set of opaque cell ids
SampleId = Any             # sample id is opaque
Direction = Any            # direction label is opaque (e.g., "+x", (axis, +1), ...)

class LHSRegionExpander:
    """
    Boundary-expansion engine over a voxelized/grid LHS space.

    This class is SINGLE-PURPOSE: it only performs expansion. It does not build grids,
    does not fetch samples by itself, and does not compute RHS metrics. All those are
    provided via external callables.

    Required callables (provided via __init__):
        - scorer(sample_ids) -> {"total_score": float, "components": Dict[str, float|int|bool]}
            *total_score* defines the greedy objective (higher is better).
            components SHOULD include:
              - "compactness" in [0,1] (from your InitialRHSClusterJudge.score)
              - "judge_pass" bool     (from your InitialRHSClusterJudge.pass)
              - optional: "support", "variance", "purity" for logging/constraints
        - fetch_region_samples(region) -> Sequence[SampleId]
            Returns unique samples in this region (deduplicated).
        - propose_shell(region, direction) -> Region
            Proposes a thin boundary shell (set of cells) to try in the given direction.

    Configuration (dict):
        {
            # directions & pacing
            "directions": List[Direction],           # round-robin order
            "max_steps": int,                        # default 10000
            "keep_global_best": bool,                # default True

            # basic gates
            "min_shell_support": int,                # default 5
            "max_region_cells": Optional[int],       # default None

            # trend & patience
            "patience": int,                         # default 8
            "trend_window": int,                     # default 6
            "epsilon": float,                        # default 1e-3 (applies to per-sample delta MA)

            # hard constraints from components (optional)
            "min_purity": Optional[float],           # default None
            "max_variance_growth": Optional[float],  # default None (relative to baseline variance)
            "require_judge_pass_after_expand": bool, # default True

            # permissive acceptance for "expand-while-compact"
            "min_delta": float,                      # default 0.0   (allow small negative deltas if you want)
            "accept_if_compact_enough": bool,        # default True
            "compact_threshold_on_accept": float,    # default 0.7
        }

    Trace (after run()):
        self.trace = {
            "initial_score": float,
            "baseline_components": Dict[str, float|int|bool],
            "best_score": float,
            "best_region_snapshot": Region or None,
            "stopped_reason": Optional[str],
            "total_attempts": int,
            "total_accepts": int,
            "per_direction": {
                direction: {
                    "deltas": List[float],          # per-sample marginal gain history
                    "totals": List[float],          # total scores after accepted steps
                    "steps_tried": int,
                    "steps_accepted": int,
                    "patience_counter": int,
                    "frozen": bool,
                    "freeze_reason": Optional[str]
                }, ...
            }
        }
    """

    # ------------------------------- ctor ---------------------------------------

    def __init__(
        self,
        scorer: Callable[[Sequence[SampleId]], Dict[str, Any]],
        fetch_region_samples: Callable[[Region], Sequence[SampleId]],
        propose_shell: Callable[[Region, Direction], Region],
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.scorer = scorer
        self.fetch_region_samples = fetch_region_samples
        self.propose_shell = propose_shell

        cfg = dict(config or {})
        self.cfg: Dict[str, Any] = {
            # directions & pacing
            "directions": cfg.get("directions", []),
            "max_steps": cfg.get("max_steps", 10_000),
            "keep_global_best": cfg.get("keep_global_best", True),

            # basic gates
            "min_shell_support": cfg.get("min_shell_support", 5),
            "max_region_cells": cfg.get("max_region_cells", None),

            # trend & patience
            "patience": cfg.get("patience", 8),
            "trend_window": cfg.get("trend_window", 6),
            "epsilon": cfg.get("epsilon", 1e-3),

            # hard constraints from components
            "min_purity": cfg.get("min_purity", None),
            "max_variance_growth": cfg.get("max_variance_growth", None),
            "require_judge_pass_after_expand": cfg.get("require_judge_pass_after_expand", True),

            # permissive acceptance
            "min_delta": cfg.get("min_delta", 0.0),
            "accept_if_compact_enough": cfg.get("accept_if_compact_enough", True),
            "compact_threshold_on_accept": cfg.get("compact_threshold_on_accept", 0.7),
        }

        # Working state
        self._region: Region = set()

        # Global trace
        self.trace: Dict[str, Any] = {
            "initial_score": float("nan"),
            "baseline_components": {},
            "best_score": float("-inf"),
            "best_region_snapshot": None,
            "stopped_reason": None,
            "total_attempts": 0,
            "total_accepts": 0,
            "per_direction": {d: self._new_dir_trace() for d in self.cfg["directions"]},
        }

    # ------------------------------- API ----------------------------------------

    def run(self, seed_region: Region) -> Region:
        """
        Execute expansion from the given seed region C0.

        Returns:
            The final region. If keep_global_best=True and a better snapshot was seen,
            returns that best snapshot.
        """
        self._region = set(seed_region)

        # Baseline scoring
        base_samples = list(self.fetch_region_samples(self._region))  # expected deduplicated by caller
        base_score = self._safe_score(base_samples)
        current_samples: List[SampleId] = list(base_samples)  # cache for incremental updates

        self.trace["initial_score"] = float(base_score.get("total_score", float("nan")))
        self.trace["best_score"] = self.trace["initial_score"]
        self.trace["best_region_snapshot"] = set(self._region) if self.cfg["keep_global_best"] else None
        self.trace["baseline_components"] = dict(base_score.get("components", {}) or {})

        steps = 0
        while steps < self.cfg["max_steps"]:
            steps += 1
            any_progress = False

            for direction in self.cfg["directions"]:
                dtrace = self.trace["per_direction"][direction]
                if dtrace["frozen"]:
                    continue

                # Propose and deduplicate shell against current region
                shell = set(self.propose_shell(self._region, direction))
                self.trace["total_attempts"] += 1
                dtrace["steps_tried"] += 1

                shell -= self._region
                if not shell:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="empty_shell")
                    continue

                # Complexity cap by cell count
                max_cells = self.cfg["max_region_cells"]
                if max_cells is not None and len(self._region | shell) > max_cells:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="max_region_cells_reached")
                    continue

                # Shell support gate
                shell_samples = list(self.fetch_region_samples(shell))
                if len(shell_samples) < self.cfg["min_shell_support"]:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="thin_shell")
                    continue

                # Score old/new (use cached current_samples)
                old_score = self._safe_score(current_samples)
                new_samples = current_samples + shell_samples
                new_score = self._safe_score(new_samples)

                s_old = float(old_score.get("total_score", float("-inf")))
                s_new = float(new_score.get("total_score", float("-inf")))
                delta = s_new - s_old
                delta_ps = delta / max(1, len(shell_samples))  # per-sample marginal gain

                # Hard constraints
                if not self._constraints_ok(new_score, self.trace["baseline_components"]):
                    # record stagnation for trend (0.0)
                    dtrace["deltas"].append(0.0)
                    self._increase_patience_and_maybe_freeze(dtrace, reason="hard_constraint")
                    continue

                # Accept / reject (with permissive options)
                delta_ok = (delta >= float(self.cfg["min_delta"]))
                if not delta_ok and self.cfg["accept_if_compact_enough"]:
                    comp = float(new_score.get("components", {}).get("compactness", 0.0))
                    if comp >= float(self.cfg["compact_threshold_on_accept"]):
                        delta_ok = True

                if delta_ok:
                    # Accept
                    self._region |= shell
                    current_samples = new_samples  # commit cache
                    dtrace["steps_accepted"] += 1
                    dtrace["patience_counter"] = 0
                    dtrace["deltas"].append(delta_ps)
                    dtrace["totals"].append(s_new)
                    self.trace["total_accepts"] += 1
                    any_progress = True

                    # Track global best
                    if self.cfg["keep_global_best"] and s_new > self.trace["best_score"]:
                        self.trace["best_score"] = s_new
                        self.trace["best_region_snapshot"] = set(self._region)

                    # Trend-based freeze (optional)
                    self._check_trend_and_maybe_freeze(dtrace, reason_hint=None)
                else:
                    # Reject (implicit rollback: do not merge shell)
                    dtrace["deltas"].append(0.0)  # record stagnation to influence trend
                    self._increase_patience_and_maybe_freeze(dtrace, reason="negative_delta")

            # Global stop: no progress and all directions frozen
            if not any_progress and all(t["frozen"] for t in self.trace["per_direction"].values()):
                self.trace["stopped_reason"] = "all_directions_frozen"
                break

        if steps >= self.cfg["max_steps"] and self.trace["stopped_reason"] is None:
            self.trace["stopped_reason"] = "max_steps_reached"

        # Rollback to best snapshot if requested
        if self.cfg["keep_global_best"] and self.trace["best_region_snapshot"] is not None:
            self._region = set(self.trace["best_region_snapshot"])

        return set(self._region)

    # ---------------------------- internals -------------------------------------

    def _new_dir_trace(self) -> Dict[str, Any]:
        """Create a fresh per-direction trace dict."""
        return {
            "deltas": [],             # per-sample marginal gains history
            "totals": [],             # total scores after accepted steps
            "steps_tried": 0,
            "steps_accepted": 0,
            "patience_counter": 0,
            "frozen": False,
            "freeze_reason": None,
        }

    def _safe_score(self, sample_ids: Sequence[SampleId]) -> Dict[str, Any]:
        """
        Invoke scorer and normalize the shape of its return to the expected dict schema.
        """
        res = self.scorer(sample_ids)
        if not isinstance(res, dict):
            res = {"total_score": float(res), "components": {}}
        res.setdefault("total_score", float("nan"))
        res.setdefault("components", {})
        return res

    def _constraints_ok(self, new_score: Dict[str, Any], baseline: Dict[str, Any]) -> bool:
        """
        Apply hard constraints derived from scorer components and baseline.
        """
        comps: Dict[str, Any] = new_score.get("components", {}) or {}

        # 1) Minimum purity (if provided)
        min_purity = self.cfg["min_purity"]
        if min_purity is not None:
            p = comps.get("purity")
            if p is None or float(p) < float(min_purity):
                return False

        # 2) Max variance growth relative to baseline (if provided)
        max_growth = self.cfg["max_variance_growth"]
        if max_growth is not None:
            base_var = baseline.get("variance")
            new_var = comps.get("variance")
            if base_var is not None and new_var is not None and float(base_var) > 0.0:
                rel = (float(new_var) - float(base_var)) / float(base_var)
                if rel > float(max_growth):
                    return False

        # 3) Require judge pass after expand (if enabled)
        if self.cfg.get("require_judge_pass_after_expand", False):
            jp = comps.get("judge_pass")
            if jp is False:  # None is treated as unknown (permit), False is hard reject
                return False

        return True

    def _check_trend_and_maybe_freeze(self, dtrace: Dict[str, Any], reason_hint: Optional[str]) -> None:
        """
        Freeze direction if moving-average per-sample marginal gain falls below epsilon.
        """
        w = max(1, int(self.cfg["trend_window"]))
        recent = dtrace["deltas"][-w:] if dtrace["deltas"] else []
        if recent:
            ma = sum(recent) / len(recent)
            if ma < float(self.cfg["epsilon"]):
                dtrace["frozen"] = True
                dtrace["freeze_reason"] = reason_hint or f"ma_per_sample_delta_below_epsilon(ma={ma:.6f})"

    def _increase_patience_and_maybe_freeze(self, dtrace: Dict[str, Any], reason: str) -> None:
        """
        Increase patience counter and freeze if patience is exceeded.
        """
        dtrace["patience_counter"] += 1
        if dtrace["patience_counter"] >= int(self.cfg["patience"]):
            dtrace["frozen"] = True
            dtrace["freeze_reason"] = reason


if __name__ == "__main__":
    # Toy RHS lookup: sample id -> continuous value (two close clusters around 1.0)
    rhs_map = {i: 1.0 + (0.01 if (i % 5) else -0.01) for i in range(200)}

    # Minimal continuous compactness: 1 / (1 + var/scale), scale=(range/4)^2
    def simple_compactness(vals: List[float]) -> float:
        if not vals:
            return 0.0
        mn, mx = min(vals), max(vals)
        scale = ((mx - mn) / 4.0) ** 2 if mx > mn else 1.0
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        return 1.0 / (1.0 + (var / (scale if scale > 0 else 1.0)))

    # A tiny scorer compatible with this expander.
    # In real pipeline, replace with InitialRHSClusterJudge-based scorer.
    def make_scorer(alpha: float = 0.5):
        def _rhs_lookup(sample_ids: Sequence[SampleId]) -> List[float]:
            return [float(rhs_map[s]) for s in sample_ids if s in rhs_map]

        def _scorer(sample_ids: Sequence[SampleId]) -> Dict[str, Any]:
            vals = _rhs_lookup(sample_ids)
            comp = simple_compactness(vals)
            judge_pass = (comp >= 0.7)
            support = len(vals)
            total = comp * (support ** alpha)
            comps = {
                "compactness": comp,
                "judge_pass": judge_pass,
                "support": support,
                # For demo we also expose "variance" if you want to enable growth constraint:
                # "variance": sum((x - (sum(vals)/max(1,len(vals))))**2 for x in vals)/max(1,len(vals))
            }
            return {"total_score": total, "components": comps}
        return _scorer

    scorer = make_scorer(alpha=0.5)

    # region is just integers; each cell id equals a sample id in this toy world
    fetch_region_samples = lambda region: list(region)

    # propose a thin shell: grow to the right (+x) by the next id
    def propose_shell(region: Region, direction: Direction) -> Region:
        if not region:
            return {0}
        if direction == "+x":
            return {max(region) + 1}
        elif direction == "-x":
            return {min(region) - 1} if min(region) > 0 else set()
        return set()

    config = {
        "directions": ["+x", "-x"],
        "min_shell_support": 1,
        "patience": 5,
        "trend_window": 5,
        "epsilon": 1e-4,
        "max_steps": 200,

        # key safeguards to avoid "expanding a cluster into nonsense"
        "require_judge_pass_after_expand": True,
        "accept_if_compact_enough": True,
        "compact_threshold_on_accept": 0.7,
        "min_delta": 0.0,

        "keep_global_best": True
    }

    expander = LHSRegionExpander(scorer, fetch_region_samples, propose_shell, config)
    final_region = expander.run(seed_region={0})
    print("Final region size:", len(final_region))
    print("Final region head:", sorted(list(final_region))[:10])
    print("Stopped reason:", expander.trace["stopped_reason"])
    print("Total accepts / attempts:", expander.trace["total_accepts"], "/", expander.trace["total_attempts"])
