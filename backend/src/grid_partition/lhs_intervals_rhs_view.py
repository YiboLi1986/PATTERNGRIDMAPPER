import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import List, Sequence, Union, Tuple, Optional, Dict, Any, Iterable
import numpy as np

RHSValue = Union[str, float, int]
RHSRow   = List[RHSValue]
CatKey   = Union[int, str] 


class LHSIntervalsRHSView:
    """
    PURE MAPPER (no expansion logic):
    Given LHS ranges (axis-aligned numeric intervals) and optional categorical equals/membership
    constraints, return:
      - matching sample indices (or external IDs if provided)
      - matching RHS rows (aligned with samples)

    Semantics:
      - Numeric dims use left-closed right-open intervals per dim: [low_j, high_j)
      - Categorical dims (optional) enforced via equality / membership
      - No boundary updates, no expansion, no side effects
    """

    def __init__(
        self,
        X: Union[np.ndarray, Sequence[Sequence[float]]],
        rhs_values: List[RHSRow],
        *,
        cat_data: Optional[Dict[CatKey, Sequence[Any]]] = None,
        sample_ids: Optional[Sequence[Any]] = None
    ):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, d)")
        n, d = X_arr.shape

        if len(rhs_values) != n:
            raise ValueError("rhs_values length must match number of samples in X")

        self.X: np.ndarray = X_arr
        self.n, self.d = n, d
        self.rhs_values: List[RHSRow] = rhs_values

        # Optional categorical data
        self.cat_data: Dict[CatKey, np.ndarray] = {}
        if cat_data:
            for k, col in cat_data.items():
                col_arr = np.asarray(col)
                if col_arr.shape[0] != n:
                    raise ValueError(f"cat_data[{k!r}] length {col_arr.shape[0]} != n {n}")
                self.cat_data[k] = col_arr

        # Optional external sample IDs
        if sample_ids is not None:
            if len(sample_ids) != n:
                raise ValueError("sample_ids length must match number of samples in X")
            self.sample_ids: Optional[List[Any]] = list(sample_ids)
        else:
            self.sample_ids = None

    # ---------- Core mapping APIs (no expansion) ----------

    def select_by_intervals(
        self,
        numeric_intervals: Sequence[Tuple[float, float]],
        cat_eq: Optional[Dict[CatKey, Union[Any, Iterable[Any]]]] = None
    ) -> np.ndarray:
        """
        Return sample indices inside the numeric box (AND optional categorical constraints).

        numeric_intervals: length == d; each is (low, high) with low < high (left-closed, right-open)
        cat_eq: { key -> value or iterable_of_values } for equality or membership.
        """
        self._check_intervals(numeric_intervals)

        mask = np.ones(self.n, dtype=bool)
        # numeric constraints
        for j, (low, high) in enumerate(numeric_intervals):
            col = self.X[:, j]
            mask &= (col >= float(low)) & (col < float(high))

        # categorical constraints
        if cat_eq:
            for key, allowed in cat_eq.items():
                if key not in self.cat_data:
                    raise KeyError(f"Categorical key {key!r} not found in cat_data")
                col = self.cat_data[key]
                if self._is_iterable_but_not_str(allowed):
                    mask &= np.isin(col, list(set(allowed)))
                else:
                    mask &= (col == allowed)

        return np.nonzero(mask)[0]

    def get_rhs(self, indices: Union[np.ndarray, Sequence[int]]) -> List[RHSRow]:
        """Return RHS rows for the given internal indices."""
        return [self.rhs_values[int(i)] for i in indices]

    def get_ids(self, indices: Union[np.ndarray, Sequence[int]]) -> List[Any]:
        """Return external sample_ids (if provided) else return internal integer indices."""
        if self.sample_ids is None:
            return [int(i) for i in indices]
        return [self.sample_ids[int(i)] for i in indices]

    def get_box_rhs(
        self,
        numeric_intervals: Sequence[Tuple[float, float]],
        cat_eq: Optional[Dict[CatKey, Union[Any, Iterable[Any]]]] = None
    ) -> Tuple[np.ndarray, List[RHSRow]]:
        """
        Convenience: (indices, rhs_rows) for a numeric box + optional categorical constraints.
        Pure retrieval—no mutation, no expansion.
        """
        idx = self.select_by_intervals(numeric_intervals, cat_eq=cat_eq)
        return idx, self.get_rhs(idx)

    # ---------- Helpers ----------

    def _check_intervals(self, numeric_intervals: Sequence[Tuple[float, float]]):
        if len(numeric_intervals) != self.d:
            raise ValueError(f"intervals length {len(numeric_intervals)} != X dims {self.d}")
        for j, (low, high) in enumerate(numeric_intervals):
            if not (isinstance(low, (int, float)) and isinstance(high, (int, float))):
                raise ValueError(f"interval {j} must be numeric (low, high)")
            if not (low < high):
                raise ValueError(f"interval {j} must satisfy low < high (got {low}, {high})")

    @staticmethod
    def _is_iterable_but_not_str(x: Any) -> bool:
        if isinstance(x, (str, bytes)):
            return False
        try:
            iter(x)
            return True
        except Exception:
            return False


if __name__ == "__main__":
    print("=== LHSIntervalsRHSView Demo (Pure Mapper) ===")
    rng = np.random.default_rng(42)

    # 1) Build a synthetic dataset
    n, d = 1000, 3
    X = rng.normal(size=(n, d))                          # LHS numeric features
    colors = rng.choice(["red", "white"], size=n, p=[0.4, 0.6])  # optional categorical column
    tiers  = rng.integers(1, 4, size=n)                  # optional categorical column {1,2,3}
    rhs = [[float(rng.normal())] for _ in range(n)]      # RHS rows (example: 1D continuous)
    sample_ids = [f"s{i:04d}" for i in range(n)]         # optional external IDs

    view = LHSIntervalsRHSView(
        X, rhs,
        cat_data={"color": colors, "tier": tiers},
        sample_ids=sample_ids
    )

    # 2) Build a high-probability box using per-dimension IQR: [Q1, Q3)
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    box = list(zip(q1, q3))  # [(low0, high0), (low1, high1), (low2, high2)]

    # 3) Choose a common categorical filter (optional)
    majority_color = "white" if (colors == "white").sum() >= (colors == "red").sum() else "red"
    cat_eq = {"color": majority_color, "tier": {2, 3}}

    # 4) Query: indices + RHS for the box (pure mapping)
    idx_box, rhs_box = view.get_box_rhs(box, cat_eq=cat_eq)
    ids_box = view.get_ids(idx_box)

    print(f"Box hits: {len(idx_box)}")
    print("First 5 IDs:", ids_box[:5])
    print("RHS head:   ", rhs_box[:3])

    # 5) Optional: show how many hits without categorical filters (for quick sanity check)
    idx_box_all, _ = view.get_box_rhs(box, cat_eq=None)
    print(f"Box hits without categorical filter: {len(idx_box_all)}")
