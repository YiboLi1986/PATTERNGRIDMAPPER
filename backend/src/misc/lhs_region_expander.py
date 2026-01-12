import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Callable, Dict, Optional, Sequence, Set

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
        - scorer(sample_ids) -> {"total_score": float, "components": Dict[str, float]}
        - fetch_region_samples(region) -> Sequence[SampleId]
        - propose_shell(region, direction) -> Region

    Configuration (dict):
        {
            "directions": List[Direction],            # round-robin order
            "min_shell_support": int,                 # default 5
            "patience": int,                          # default 8
            "trend_window": int,                      # default 6
            "epsilon": float,                         # default 1e-3
            "max_steps": int,                         # default 10000
            "max_region_cells": Optional[int],        # default None
            "min_purity": Optional[float],            # default None
            "max_variance_growth": Optional[float],   # default None (relative to baseline)
            "keep_global_best": bool                  # default True
        }

    Trace (after run()):
        - self.trace: Dict with global info and per-direction stats, e.g.:
          {
            "initial_score": float,
            "baseline_components": Dict[str, float],
            "best_score": float,
            "best_region_snapshot": Region or None,
            "stopped_reason": Optional[str],
            "total_attempts": int,
            "total_accepts": int,
            "per_direction": {
                direction: {
                    "deltas": List[float],
                    "totals": List[float],
                    "steps_tried": int,
                    "steps_accepted": int,
                    "patience_counter": int,
                    "frozen": bool,
                    "freeze_reason": Optional[str]
                },
                ...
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
            "directions": cfg.get("directions", []),
            "min_shell_support": cfg.get("min_shell_support", 5),
            "patience": cfg.get("patience", 8),
            "trend_window": cfg.get("trend_window", 6),
            "epsilon": cfg.get("epsilon", 1e-3),
            "max_steps": cfg.get("max_steps", 10_000),
            "max_region_cells": cfg.get("max_region_cells", None),
            "min_purity": cfg.get("min_purity", None),
            "max_variance_growth": cfg.get("max_variance_growth", None),
            "keep_global_best": cfg.get("keep_global_best", True),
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
        base_samples = self.fetch_region_samples(self._region)
        base_score = self._safe_score(base_samples)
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

                shell = self.propose_shell(self._region, direction)
                self.trace["total_attempts"] += 1
                dtrace["steps_tried"] += 1

                if not shell:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="empty_shell")
                    continue

                # Complexity cap by cell count
                max_cells = self.cfg["max_region_cells"]
                if max_cells is not None and len(self._region | shell) > max_cells:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="max_region_cells_reached")
                    continue

                # Shell support gate
                shell_samples = self.fetch_region_samples(shell)
                if len(shell_samples) < self.cfg["min_shell_support"]:
                    self._increase_patience_and_maybe_freeze(dtrace, reason="thin_shell")
                    continue

                # Score old/new
                current_samples = self.fetch_region_samples(self._region)
                old_score = self._safe_score(current_samples)
                new_score = self._safe_score(current_samples + list(shell_samples))

                s_old = float(old_score.get("total_score", float("-inf")))
                s_new = float(new_score.get("total_score", float("-inf")))
                delta = s_new - s_old

                # Hard constraints
                if not self._constraints_ok(new_score, self.trace["baseline_components"]):
                    self._increase_patience_and_maybe_freeze(dtrace, reason="hard_constraint")
                    continue

                # Accept / reject
                if delta >= 0.0:
                    # Accept
                    self._region |= shell
                    dtrace["steps_accepted"] += 1
                    dtrace["patience_counter"] = 0
                    dtrace["deltas"].append(delta)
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

        # Rollback to best snapshot if requested
        if self.cfg["keep_global_best"] and self.trace["best_region_snapshot"] is not None:
            self._region = set(self.trace["best_region_snapshot"])

        return set(self._region)

    # ---------------------------- internals -------------------------------------

    def _new_dir_trace(self) -> Dict[str, Any]:
        """Create a fresh per-direction trace dict."""
        return {
            "deltas": [],             # marginal gains history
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
            # normalize non-dict results (defensive)
            res = {"total_score": float(res), "components": {}}
        res.setdefault("total_score", float("nan"))
        res.setdefault("components", {})
        return res

    def _constraints_ok(self, new_score: Dict[str, Any], baseline: Dict[str, float]) -> bool:
        """
        Apply hard constraints derived from scorer components and baseline.
        """
        comps: Dict[str, float] = new_score.get("components", {}) or {}

        # Minimum purity (if provided)
        min_purity = self.cfg["min_purity"]
        if min_purity is not None:
            p = comps.get("purity")
            if p is None or p < float(min_purity):
                return False

        # Max variance growth relative to baseline (if provided)
        max_growth = self.cfg["max_variance_growth"]
        if max_growth is not None:
            base_var = baseline.get("variance")
            new_var = comps.get("variance")
            if base_var is not None and new_var is not None and base_var > 0:
                rel = (new_var - base_var) / base_var
                if rel > float(max_growth):
                    return False

        return True

    def _check_trend_and_maybe_freeze(self, dtrace: Dict[str, Any], reason_hint: Optional[str]) -> None:
        """
        Freeze direction if moving-average marginal gain falls below epsilon.
        """
        w = max(1, int(self.cfg["trend_window"]))
        recent = dtrace["deltas"][-w:] if dtrace["deltas"] else []
        if recent:
            ma = sum(recent) / len(recent)
            if ma < float(self.cfg["epsilon"]):
                dtrace["frozen"] = True
                dtrace["freeze_reason"] = reason_hint or f"smoothed_delta_below_epsilon(ma={ma:.6f})"

    def _increase_patience_and_maybe_freeze(self, dtrace: Dict[str, Any], reason: str) -> None:
        """
        Increase patience counter and freeze if patience is exceeded.
        """
        dtrace["patience_counter"] += 1
        if dtrace["patience_counter"] >= int(self.cfg["patience"]):
            dtrace["frozen"] = True
            dtrace["freeze_reason"] = reason


if __name__ == "__main__":
    # dummy scorer: score = number of samples
    scorer = lambda sample_ids: {
        "total_score": float(len(sample_ids)),
        "components": {"support": len(sample_ids), "purity": 1.0, "variance": 0.0}
    }

    # region is just integers; each cell = one sample
    fetch_region_samples = lambda region: list(region)

    # expand shell = add max(region)+1
    def propose_shell(region, direction):
        if not region:
            return {0}
        return {max(region) + 1}

    config = {
        "directions": ["+x"],
        "min_shell_support": 1,
        "patience": 3,
        "trend_window": 2,
        "epsilon": 0.01,
        "max_steps": 10,
        "keep_global_best": True
    }

    expander = LHSRegionExpander(scorer, fetch_region_samples, propose_shell, config)
    final_region = expander.run(seed_region={0})
    print("Final region:", final_region)
    print("Trace:", expander.trace)
