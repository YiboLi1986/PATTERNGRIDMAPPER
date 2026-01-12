import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import math

Region = Set[Any]
Direction = Any


class LHSRegionExpanderLabel1D:
    """
    Classification-only boundary expander with per-direction Scout→Select→Commit.

    Usage:
        exp = LHSRegionExpanderLabel1D(
            target_label=<your target RHS label>,
            p_global=<global prior Pr(Y==target_label)>,
            propose_shell=your_propose_shell_fn,
            get_counts_for_cells=your_counts_fn,
            directions=["+x","-x","+y","-y"],   # any hashable labels in a round-robin order
            config={ ... }                     # optional hyperparameters (see below)
        )
        final_region = exp.run(seed_region)

    Required external callables:
        propose_shell(region, direction) -> Region
        get_counts_for_cells(cells) -> (hit_count, total_count)

    Configuration (dict, all keys optional with safe defaults):
        {
            # Shell-level guards
            "shell_min_support": 5,            # minimum |Δ| to consider a shell
            "shell_purity_min": 0.65,          # p_Δ >= this to remain in scouting

            # Prefix-level hard gates (for eligible candidates):
            "purity_min": 0.85,                # p_t >= this after burn-in
            "lift_min": None,                  # L_t >= this (e.g., 1.2); None to disable
            "N_min": 30,                       # N_t >= this

            # Burn-in: before N_t reaches burn_in_N, use looser seed_purity_min
            "burn_in_N": 30,
            "seed_purity_min": 0.70,

            # Scoring exponents (S = p_hat^alpha * N^beta * L^gamma)
            "alpha": 1.0,
            "beta": 0.5,
            "gamma": 0.5,

            # Robustness
            "use_wilson": True,                # use Wilson lower bound for p_hat
            "wilson_z": 1.96,                  # z-score for Wilson (1.96≈95% CI)

            # Scouting budget / early stop per direction
            "per_direction_budget": 50,        # max shells to scout per direction in one round
            "consecutive_bad_shell_limit": 3,  # stop scouting if p_Δ < shell_purity_min for r times

            # Global convergence
            "max_rounds": 20,                  # max outer rounds
            "epsilon_global": 1e-6,            # stop if global-score improvement < epsilon in a round

            # Complexity penalty (kept off by default; see _score())
            "complexity_lambda": 0.0           # lambda * complexity(region); complexity not computed here
        }
    """

    def __init__(
        self,
        target_label: Any,
        p_global: float,
        propose_shell: Callable[[Region, Direction], Region],
        get_counts_for_cells: Callable[[Region], Tuple[int, int]],
        directions: Sequence[Direction],
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        # External
        self.target_label = target_label
        self.p_global = max(float(p_global), 1e-12)  # avoid zero in lift
        self.propose_shell = propose_shell
        self.get_counts_for_cells = get_counts_for_cells
        self.directions = list(directions)

        # Config with defaults
        cfg = dict(config or {})
        self.cfg: Dict[str, Any] = {
            "shell_min_support":        cfg.get("shell_min_support", 5),
            "shell_purity_min":         cfg.get("shell_purity_min", 0.65),
            "purity_min":               cfg.get("purity_min", 0.85),
            "lift_min":                 cfg.get("lift_min", None),
            "N_min":                    cfg.get("N_min", 30),

            "burn_in_N":                cfg.get("burn_in_N", 30),
            "seed_purity_min":          cfg.get("seed_purity_min", 0.70),

            "alpha":                    float(cfg.get("alpha", 1.0)),
            "beta":                     float(cfg.get("beta", 0.5)),
            "gamma":                    float(cfg.get("gamma", 0.5)),

            "use_wilson":               bool(cfg.get("use_wilson", True)),
            "wilson_z":                 float(cfg.get("wilson_z", 1.96)),

            "per_direction_budget":     int(cfg.get("per_direction_budget", 50)),
            "consecutive_bad_shell_limit": int(cfg.get("consecutive_bad_shell_limit", 3)),

            "max_rounds":               int(cfg.get("max_rounds", 20)),
            "epsilon_global":           float(cfg.get("epsilon_global", 1e-6)),

            "complexity_lambda":        float(cfg.get("complexity_lambda", 0.0)),
        }

        # Working state
        self._region: Region = set()
        self._N: int = 0              # total count in current region
        self._n_pos: int = 0          # positive (target_label) count in current region

        # Global best snapshot (for ultra-light rollback)
        self._best_score: float = -math.inf
        self._best_region: Optional[Region] = None
        self._best_counts: Tuple[int, int] = (0, 0)  # (n_pos, N)

    # ------------------------- Public API -------------------------

    @property
    def region(self) -> Region:
        """Return a copy of the current region (set of cell ids)."""
        return set(self._region)

    def run(self, seed_region: Region) -> Region:
        """
        Execute multi-round Scout→Select→Commit across directions.

        Args:
            seed_region: initial set of cell ids (C0). The target class is assumed fixed
                         (e.g., majority in C0 decided externally).

        Returns:
            Final region. The internal global-best snapshot is used as the return value.
        """
        # Initialize region and counts
        self._region = set(seed_region)
        self._n_pos, self._N = self._get_counts_or_zero(self._region)

        # Initialize best snapshot
        base_score = self._score_region(self._n_pos, self._N)
        self._set_best_if_better(base_score)

        last_global_score = base_score

        # Outer rounds
        rounds = 0
        while rounds < self.cfg["max_rounds"]:
            rounds += 1
            committed_in_round = False

            # Round-robin over directions
            for d in self.directions:
                committed = self._scout_select_commit_one_direction(d)
                committed_in_round = committed_in_round or committed

            # Check convergence
            current_global_score = self._score_region(self._n_pos, self._N)
            improvement = current_global_score - last_global_score
            last_global_score = current_global_score

            if not committed_in_round or improvement < self.cfg["epsilon_global"]:
                break

        # Return best snapshot rather than last state (more robust)
        if self._best_region is not None:
            self._region = set(self._best_region)
            self._n_pos, self._N = self._best_counts

        return set(self._region)

    # ---------------------- Internal: one direction ----------------------

    def _scout_select_commit_one_direction(self, direction: Direction) -> bool:
        """
        Scout along a single direction, select the best prefix, and commit if beneficial.

        Returns:
            True if any shells were committed; False otherwise.
        """
        if self.cfg["per_direction_budget"] <= 0:
            return False

        # Shadow region starts from current region
        shadow_region: Region = set(self._region)
        n_pos0, N0 = self._n_pos, self._N

        # Per-step records
        shells: List[Region] = []                # Δ_t cells
        m_pos_list: List[int] = []               # per-shell positive counts m_t
        m_tot_list: List[int] = []               # per-shell total counts |Δ_t|
        N_prefix: List[int] = []                 # cumulative N_t
        n_pos_prefix: List[int] = []             # cumulative n_t
        score_prefix: List[float] = []           # S_t

        # Scouting loop
        bad_streak = 0
        for step in range(self.cfg["per_direction_budget"]):
            shell = self.propose_shell(shadow_region, direction)
            if not shell:
                break

            m_pos, m_tot = self._get_counts_or_zero(shell)
            if m_tot < self.cfg["shell_min_support"]:
                # treat as bad shell and stop
                break

            p_delta = m_pos / max(m_tot, 1)
            if p_delta < self.cfg["shell_purity_min"]:
                bad_streak += 1
                if bad_streak >= self.cfg["consecutive_bad_shell_limit"]:
                    break
                # To keep scouting moving forward (avoid re-proposing the same shell),
                # advance the shadow region even if we discard this shell from the prefix.
                shadow_region |= shell
                continue
            else:
                bad_streak = 0

            # Accept shell into prefix sequence (for selection phase)
            shells.append(shell)
            m_pos_list.append(m_pos)
            m_tot_list.append(m_tot)

            # Update shadow region for next proposal
            shadow_region |= shell

            # Compute prefix cumulative stats and score
            n_pos_t = n_pos0 + sum(m_pos_list)
            N_t = N0 + sum(m_tot_list)
            p_t = n_pos_t / max(N_t, 1)
            L_t = p_t / self.p_global
            p_hat = self._wilson_lower_bound(n_pos_t, N_t, self.cfg["wilson_z"]) if self.cfg["use_wilson"] else p_t
            S_t = self._score(p_hat, N_t, L_t)

            n_pos_prefix.append(n_pos_t)
            N_prefix.append(N_t)
            score_prefix.append(S_t)

        # Nothing to select
        if not shells:
            return False

        # Select best prefix cut under gates
        candidate_indices = self._eligible_prefix_indices(n_pos_prefix, N_prefix)
        if not candidate_indices:
            return False

        # Rule: pick argmax S_t
        best_idx = max(candidate_indices, key=lambda i: score_prefix[i])

        # Commit: union first k shells
        k = best_idx + 1
        commit_cells: Region = set().union(*shells[:k]) if k > 0 else set()
        n_pos_commit = sum(m_pos_list[:k])
        N_commit = sum(m_tot_list[:k])

        if N_commit <= 0:
            return False

        # Update current region and counts
        self._region |= commit_cells
        self._n_pos += n_pos_commit
        self._N += N_commit

        # Update best snapshot if improved
        self._set_best_if_better(self._score_region(self._n_pos, self._N))

        return True

    # ---------------------- Internal: scoring & gates ----------------------

    def _eligible_prefix_indices(self, n_pos_prefix: List[int], N_prefix: List[int]) -> List[int]:
        """
        Apply prefix-level hard gates and return eligible indices (0-based).
        """
        indices: List[int] = []
        p_min = float(self.cfg["purity_min"])
        N_min = int(self.cfg["N_min"])
        burn_in_N = int(self.cfg["burn_in_N"])
        seed_purity_min = float(self.cfg["seed_purity_min"])
        lift_min = self.cfg["lift_min"]

        for i, (n_t, N_t) in enumerate(zip(n_pos_prefix, N_prefix)):
            if N_t <= 0:
                continue
            p_t = n_t / N_t
            # burn-in vs. formal threshold
            thr = seed_purity_min if N_t < burn_in_N else p_min
            if p_t < thr:
                continue
            if N_t < N_min:
                continue
            if lift_min is not None:
                L_t = (p_t / self.p_global) if self.p_global > 0 else float("inf")
                if L_t < float(lift_min):
                    continue
            indices.append(i)

        return indices

    def _score_region(self, n_pos: int, N: int) -> float:
        """
        Score the current region (global) using S = p_hat^alpha * N^beta * L^gamma.
        """
        if N <= 0:
            return -math.inf
        p = n_pos / N
        L = p / self.p_global if self.p_global > 0 else float("inf")
        p_hat = self._wilson_lower_bound(n_pos, N, self.cfg["wilson_z"]) if self.cfg["use_wilson"] else p
        return self._score(p_hat, N, L)

    def _score(self, p_hat: float, N: int, L: float) -> float:
        """
        Compute S = p_hat^alpha * N^beta * L^gamma - lambda * Complexity(region).

        Note: Complexity penalty is provided only as a hook here (lambda > 0),
        but this class does not compute a complexity term. If you want to use it,
        you can incorporate complexity outside and pass a negative lambda (or keep 0).
        """
        a = self.cfg["alpha"]
        b = self.cfg["beta"]
        c = self.cfg["gamma"]
        lam = self.cfg["complexity_lambda"]

        # Clamp to avoid nan/negatives due to numerical quirks
        p_hat = max(min(p_hat, 1.0), 1e-12)
        L = max(L, 1e-12)
        N_term = max(float(N), 1.0)

        score = (p_hat ** a) * (N_term ** b) * (L ** c)
        if lam != 0.0:
            score -= lam * 0.0  # placeholder: complexity is not computed in this class
        return float(score)

    # ---------------------- Internal: utilities ----------------------

    def _get_counts_or_zero(self, cells: Region) -> Tuple[int, int]:
        """
        Invoke get_counts_for_cells(cells), guarding against None/invalid returns.
        Returns (n_pos, N).
        """
        if not cells:
            return (0, 0)
        res = self.get_counts_for_cells(cells)
        if not isinstance(res, tuple) or len(res) != 2:
            return (0, 0)
        n_pos, N = int(res[0]), int(res[1])
        if N < 0 or n_pos < 0:
            return (0, 0)
        if n_pos > N:
            n_pos = N
        return (n_pos, N)

    @staticmethod
    def _wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
        """
        Wilson score interval lower bound for a Bernoulli proportion.

        Args:
            successes: number of positive outcomes
            n:         number of trials
            z:         z-score (1.96 ~ 95% confidence)

        Returns:
            Lower bound in [0,1].
        """
        if n <= 0:
            return 0.0
        p = successes / n
        z2 = z * z
        denom = 1.0 + z2 / n
        center = p + z2 / (2.0 * n)
        margin = z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
        lower = (center - margin) / denom
        return float(max(0.0, min(1.0, lower)))

    def _set_best_if_better(self, score: float) -> None:
        """Update the global-best snapshot if the given score is higher."""
        if score > self._best_score:
            self._best_score = score
            self._best_region = set(self._region)
            self._best_counts = (self._n_pos, self._N)


if __name__ == "__main__":
    # ---- Toy 1D grid with piecewise label prevalence -------------------------------------------
    # Cells are integers [0..30]. Each cell has a (hit, total) pair for the target label.
    cell_stats = {}  # cell_id -> (hit_pos, total)
    for i in range(0, 6):    # very pure
        cell_stats[i] = (9, 10)
    for i in range(6, 9):    # high purity
        cell_stats[i] = (8, 10)
    for i in range(9, 12):   # moderate
        cell_stats[i] = (6, 10)
    for i in range(12, 20):  # background
        cell_stats[i] = (3, 10)
    for i in range(20, 26):  # low
        cell_stats[i] = (2, 10)
    for i in range(26, 31):  # very low
        cell_stats[i] = (1, 10)

    # Global prior p_global = Pr(Y == target_label) over the chosen baseline population
    total_hits = sum(h for (h, t) in cell_stats.values())
    total_cnts = sum(t for (h, t) in cell_stats.values())
    p_global = total_hits / total_cnts

    # --- External callables required by the expander ---------------------------------------------
    # Map a region (set of ints) to aggregated (hit, total)
    get_counts_for_cells = lambda cells: (
        sum(cell_stats.get(c, (0, 0))[0] for c in cells),
        sum(cell_stats.get(c, (0, 0))[1] for c in cells),
    )

    # One-step shell proposal along ±x on a 1D line
    FIRST_CELL, LAST_CELL = 0, 30
    def propose_shell(region, direction):
        if not region:
            return {0}
        if direction == "+x":
            m = max(region)
            nxt = m + 1
            return {nxt} if nxt <= LAST_CELL else set()
        elif direction == "-x":
            n = min(region)
            prv = n - 1
            return {prv} if prv >= FIRST_CELL else set()
        # Unknown direction
        return set()

    # --- Config: thresholds/budgets tuned for this toy case --------------------------------------
    config = {
        "shell_min_support": 5,
        "shell_purity_min": 0.60,   # skip shells clearly outside the domain
        "purity_min": 0.85,         # require high purity after burn-in
        "lift_min": 1.10,           # optional: ensure enrichment vs global prior
        "N_min": 20,
        "burn_in_N": 20,
        "seed_purity_min": 0.70,
        "alpha": 1.0,
        "beta": 0.5,
        "gamma": 0.5,
        "use_wilson": True,
        "wilson_z": 1.96,
        "per_direction_budget": 12,
        "consecutive_bad_shell_limit": 2,
        "max_rounds": 5,
        "epsilon_global": 0.0,      # stop when no direction commits in a round
        "complexity_lambda": 0.0,
    }

    # --- Instantiate and run ---------------------------------------------------------------------
    # Target label is symbolic here; counts already represent "hit == target_label".
    exp = LHSRegionExpanderLabel1D(
        target_label=1,
        p_global=p_global,
        propose_shell=propose_shell,
        get_counts_for_cells=get_counts_for_cells,
        directions=["-x", "+x"],     # try both sides
        config=config,
    )

    seed_region = {6}                # start near the high-purity block
    final_region = exp.run(seed_region)

    # --- Report results --------------------------------------------------------------------------
    n_pos_final, N_final = get_counts_for_cells(final_region)
    p_final = n_pos_final / N_final if N_final > 0 else float("nan")
    lift_final = (p_final / p_global) if p_global > 0 else float("inf")

    print("p_global (baseline prior):", round(p_global, 4))
    print("Seed region:", seed_region)
    print("Final region:", sorted(final_region))
    print("Final counts: n_pos =", n_pos_final, " / N =", N_final)
    print("Final purity p:", round(p_final, 4))
    print("Final lift:", round(lift_final, 4))



