import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import math
from pprint import pprint
from typing import List, Dict, Any, Optional, Tuple

from backend.src.data_io.file_reader import FileReader


class LHSGridCellBuilder:
    """
    A simplified LHS grid cell builder that assumes the dataset has been preprocessed.
    - Expects a processed CSV containing stable columns.
    - Computes per-feature min/max (numeric), partitions features by equal-width bins,
      and builds grid cells by assigning samples to bin-combinations.

    Assumptions:
        - Processed CSV should contain only stable values for the selected features.
        - Features can be numeric or categorical (derived from meta.json).
        - Missing/invalid values are simply skipped during cell assignment.
    """

    def __init__(
        self,
        processed_csv_path: str,
        feature_names: List[str],
        meta_json_path: Optional[str] = None,
        id_column: Optional[str] = None
    ):
        """
        Args:
            processed_csv_path (str): Path to processed CSV (output of DatasetPreprocessor).
            feature_names (List[str]): Features to use for grid cells, must exist in CSV.
            meta_json_path (Optional[str]): Path to meta.json for types and numeric ranges.
            id_column (Optional[str]): Optional id column; otherwise row index is used.
        """
        self.rows = FileReader.read_csv(processed_csv_path) or []
        self.feature_names = feature_names
        self.id_column = id_column

        self.types: Dict[str, str] = {}           # feature -> "numeric" | "categorical"
        self.numeric_range: Dict[str, Dict[str, float]] = {}

        if meta_json_path:
            meta = FileReader.load_json(meta_json_path) or {}
            self.types = meta.get("types", {})
            self.numeric_range = meta.get("numeric_range", {})

        # If meta missing, infer minimal info from current CSV
        if not self.types:
            self._infer_types_minimal()

    # ---------- Public APIs ----------

    def get_feature_min_max(self) -> Dict[str, Dict[str, Optional[float]]]:
        """
        Returns numeric min/max for requested features; categorical returns None.
        """
        out: Dict[str, Dict[str, Optional[float]]] = {}
        for f in self.feature_names:
            if self.types.get(f) == "numeric":
                rng = self.numeric_range.get(f, None)
                if rng:
                    out[f] = {"min": rng["min"], "max": rng["max"]}
                else:
                    out[f] = {"min": None, "max": None}
            else:
                out[f] = {"min": None, "max": None}
        return out

    def build_feature_partitions(self, dividers: List[int]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Builds per-feature bins:
            - numeric: equal-width bins (count = divider[i], min/max from meta or inferred)
            - categorical: one bin per unique category (divider ignored)

        Returns:
            feature -> list of bins; numeric bin: {"idx", "start", "end", "closed"},
            categorical bin: {"idx", "category"}.
        """
        if len(dividers) != len(self.feature_names):
            raise ValueError("Divider length must match feature_names length.")

        partitions: Dict[str, List[Dict[str, Any]]] = {}
        for i, f in enumerate(self.feature_names):
            t = self.types.get(f, "numeric")
            if t == "numeric":
                d = max(1, int(dividers[i]))
                bins = self._make_equal_width_bins(f, d)
                partitions[f] = bins
            else:
                cats = sorted({r.get(f, "") for r in self.rows if r.get(f, "") != ""})
                partitions[f] = [{"idx": j, "category": c} for j, c in enumerate(cats)]
        return partitions

    def build_cells_for_dividers(self, dividers: List[int]) -> Dict[str, Dict[str, Any]]:
        """
        Assigns samples into grid cells defined by the feature bins.

        Returns:
            cell_id -> {
                "cell_id": str,
                "feature_bins": {feature: {"idx": int, "range"/"category": ...}},
                "samples": [{"id": "...", "values": {...}}],
                "count": int
            }
        """
        parts = self.build_feature_partitions(dividers)
        sig = "d" + "-".join(
            str(max(1, int(dividers[i]))) if self.types.get(f) == "numeric" else str(len(parts[f]))
            for i, f in enumerate(self.feature_names)
        )

        cells: Dict[str, Dict[str, Any]] = {}
        for ridx, row in enumerate(self.rows):
            sid = row.get(self.id_column) if self.id_column else str(ridx)
            indices: List[int] = []
            fmeta: Dict[str, Dict[str, Any]] = {}
            valid = True

            for i, f in enumerate(self.feature_names):
                t = self.types.get(f, "numeric")
                v_raw = row.get(f, None)
                if v_raw in (None, ""):
                    valid = False
                    break

                if t == "numeric":
                    v = self._to_float(v_raw)
                    if v is None:
                        valid = False
                        break
                    bidx, meta = self._locate_numeric_bin(parts[f], v)
                else:
                    bidx, meta = self._locate_categorical_bin(parts[f], str(v_raw))
                    if bidx is None:
                        valid = False
                        break

                indices.append(bidx)
                fmeta[f] = meta

            if not valid:
                continue

            cell_id = "_".join(str(k) for k in indices) + "@" + sig
            if cell_id not in cells:
                cells[cell_id] = {"cell_id": cell_id, "feature_bins": fmeta, "samples": [], "count": 0}

            sample_values = {f: row.get(f) for f in self.feature_names}
            cells[cell_id]["samples"].append({"id": sid, "values": sample_values})
            cells[cell_id]["count"] += 1

        return cells

    def build_cells_for_many(self, many_dividers: List[List[int]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """
        Batch version of build_cells_for_dividers.

        Returns:
            divider_signature -> cells dict
        """
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for divs in many_dividers:
            cells = self.build_cells_for_dividers(divs)
            sig = next(iter(cells)) .split("@")[1] if cells else "d" + "-".join(map(str, divs))
            out[sig] = cells
        return out

    # ---------- Helpers ----------

    def _infer_types_minimal(self) -> None:
        """Minimal fallback inference for types and numeric ranges."""
        for f in self.feature_names:
            vals = [r.get(f) for r in self.rows if r.get(f) not in (None, "")]
            is_num = True
            arr = []
            for v in vals:
                fv = self._to_float(v)
                if fv is None:
                    is_num = False
                    break
                arr.append(fv)
            self.types[f] = "numeric" if is_num else "categorical"
            if is_num and arr:
                mn, mx = min(arr), max(arr)
                if math.isclose(mn, mx):
                    eps = 1e-9
                    mn, mx = mn - eps, mx + eps
                self.numeric_range[f] = {"min": mn, "max": mx}

    def _make_equal_width_bins(self, feature: str, d: int) -> List[Dict[str, Any]]:
        rng = self.numeric_range.get(feature, None)
        if not rng:
            raise ValueError(f"No numeric range for feature {feature}.")
        mn, mx = rng["min"], rng["max"]
        width = (mx - mn) / d
        bins = []
        for i in range(d):
            start = mn + i * width
            end = mn + (i + 1) * width if i < d - 1 else mx
            bins.append({"idx": i, "start": start, "end": end, "closed": "[)"})
        return bins

    @staticmethod
    def _to_float(x: Any) -> Optional[float]:
        try:
            return float(x)
        except Exception:
            return None

    @staticmethod
    def _locate_numeric_bin(bins: List[Dict[str, Any]], v: float) -> Tuple[int, Dict[str, Any]]:
        for b in bins:
            start, end = b["start"], b["end"]
            last = (b["idx"] == len(bins) - 1)
            if (v >= start and v < end) or (last and math.isclose(v, end)):
                return b["idx"], {"idx": b["idx"], "type": "numeric", "range": [start, end], "closed": b["closed"]}
        lastb = bins[-1]
        return lastb["idx"], {"idx": lastb["idx"], "type": "numeric", "range": [lastb["start"], lastb["end"]], "closed": lastb["closed"]}

    @staticmethod
    def _locate_categorical_bin(bins: List[Dict[str, Any]], cat: str) -> Tuple[Optional[int], Dict[str, Any]]:
        for b in bins:
            if b.get("category") == cat:
                return b["idx"], {"idx": b["idx"], "type": "categorical", "category": cat}
        return None, {}

if __name__ == "__main__":
    PROCESSED_CSV = "backend/src/data/processed/wine_quality/processed.csv"
    META_JSON = "backend/src/data/processed/wine_quality/meta.json"

    # Choose a small subset of features for demo
    FEATURES = ["alcohol", "density", "residual sugar", "pH"]
    DIVIDERS = [5, 5, 5, 5]

    builder = LHSGridCellBuilder(
        processed_csv_path=PROCESSED_CSV,
        feature_names=FEATURES,
        meta_json_path=META_JSON,
        id_column=None  # row index will be used as ID
    )

    print("=== Feature min/max ===")
    pprint(builder.get_feature_min_max())

    print("\n=== Building cells ===")
    cells = builder.build_cells_for_dividers(DIVIDERS)

    print(f"Processed {len(builder.rows)} samples -> {len(cells)} non-empty cells")

    # Show densest cells
    densest = sorted(cells.values(), key=lambda c: c["count"], reverse=True)[:5]
    print("\nTop-5 densest cells (cell_id -> count):")
    for c in densest:
        print("  ", c["cell_id"], "->", c["count"])
