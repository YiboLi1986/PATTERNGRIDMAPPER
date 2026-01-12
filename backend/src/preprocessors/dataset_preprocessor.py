import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import csv
import json
import math
from pprint import pprint
from typing import List, Dict, Any, Optional

from backend.src.data_io.file_reader import FileReader

class DatasetPreprocessor:
    """
    A lightweight dataset preprocessor.
    - Selects requested columns (features + optional id column).
    - Infers feature types (numeric vs categorical).
    - Computes min/max for numeric features.
    - Handles missing values according to a simple policy.
    - Saves a cleaned CSV and a metadata JSON for downstream grid building.

    Notes:
        - This class keeps the logic simple so that downstream components
          (e.g., LHSGridCellBuilder) can assume the data is clean.
        - The original raw CSV is never modified.
    """

    def __init__(
        self,
        raw_csv_path: str,
        feature_names: List[str],
        id_column: Optional[str] = None,
        missing_policy: str = "drop_row_if_any_missing",  # or "skip_on_grid"
        delimiter: str = ",",
        encoding: str = "utf-8",
        auto_detect_delimiter: bool = True,
    ):
        """
        Args:
            raw_csv_path (str): Path to the raw CSV.
            feature_names (List[str]): Features to keep.
            id_column (Optional[str]): Optional sample id column. If None, row index can be used later.
            missing_policy (str): 
                - "drop_row_if_any_missing": drop row if any selected column is missing.
                - "skip_on_grid": keep rows now; downstream grid logic may skip invalid entries.
            delimiter (str): Fallback delimiter if auto-detection fails.
            encoding (str): File encoding.
            auto_detect_delimiter (bool): If True, try to detect delimiter via csv.Sniffer.
        """
        self.raw_csv_path = raw_csv_path
        self.feature_names = feature_names
        self.id_column = id_column
        self.missing_policy = missing_policy
        self.delimiter = delimiter
        self.encoding = encoding
        self.auto_detect_delimiter = auto_detect_delimiter

        # Read rows with auto-sniff (if enabled) else with provided delimiter
        self.rows: List[Dict[str, str]] = self._read_rows() or []

        self.meta: Dict[str, Any] = {
            "id_column": id_column,
            "features": feature_names,
            "types": {},          # feature -> "numeric" | "categorical"
            "numeric_range": {},  # feature -> {"min": float, "max": float}
            "source": {
                "path": raw_csv_path,
                "encoding": encoding
            }
        }

    # ---------------- Public API ----------------

    def fit_transform(self) -> List[Dict[str, Any]]:
        """
        Loads raw rows, selects columns, infers types, computes numeric ranges,
        and applies the missing-value policy. Returns processed rows.
        """
        selected_cols = [*self.feature_names]
        if self.id_column:
            selected_cols = [self.id_column] + selected_cols

        if not self.rows:
            # Nothing to process; return empty.
            return []

        # 1) Type inference
        for f in self.feature_names:
            vals = [r.get(f) for r in self.rows if r.get(f) not in (None, "")]
            is_numeric = True
            numeric_vals = []
            for v in vals:
                try:
                    fv = float(v)
                    numeric_vals.append(fv)
                except Exception:
                    is_numeric = False
                    break
            self.meta["types"][f] = "numeric" if is_numeric else "categorical"

            if is_numeric and numeric_vals:
                mn, mx = min(numeric_vals), max(numeric_vals)
                if math.isclose(mn, mx):
                    eps = 1e-9
                    mn, mx = mn - eps, mx + eps
                self.meta["numeric_range"][f] = {"min": mn, "max": mx}

        # 2) Select columns + apply missing policy
        processed: List[Dict[str, Any]] = []
        for r in self.rows:
            row = {c: r.get(c, "") for c in selected_cols}
            if self.missing_policy == "drop_row_if_any_missing":
                if any(row[c] in (None, "") for c in selected_cols):
                    continue
            processed.append(row)

        return processed

    def save_processed(self, processed_rows: List[Dict[str, Any]], csv_out_path: str, meta_out_path: str) -> None:
        """
        Saves processed rows (CSV) and metadata (JSON).

        Args:
            processed_rows (List[Dict[str, Any]]): Rows returned by fit_transform().
            csv_out_path (str): Output CSV file path.
            meta_out_path (str): Output metadata JSON file path.

        Raises:
            ValueError: If processed_rows is empty.
        """
        if not processed_rows:
            raise ValueError("No processed rows to save.")

        os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
        os.makedirs(os.path.dirname(meta_out_path), exist_ok=True)

        # Write CSV
        import csv as _csv
        header = list(processed_rows[0].keys())
        with open(csv_out_path, "w", encoding=self.encoding, newline="") as f:
            w = _csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(processed_rows)

        # Write META
        with open(meta_out_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    # ---------------- Internal Helpers ----------------

    def _read_rows(self) -> Optional[List[Dict[str, str]]]:
        """
        Reads CSV rows with optional delimiter auto-detection.
        Returns a list of dict rows or None on error.
        """
        delim = self.delimiter
        if self.auto_detect_delimiter:
            sniffed = self._sniff_delimiter(self.raw_csv_path, self.encoding)
            if sniffed:
                delim = sniffed
        return FileReader.read_csv(self.raw_csv_path, delimiter=delim, encoding=self.encoding)

    @staticmethod
    def _sniff_delimiter(path: str, encoding: str) -> Optional[str]:
        """
        Tries to detect CSV delimiter using csv.Sniffer on a small sample.

        Returns:
            Optional[str]: Detected delimiter (e.g., ';', ',', '\\t', '|') or None if detection fails.
        """
        try:
            with open(path, "r", encoding=encoding, newline="") as f:
                sample = f.read(4096)
                dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
                return dialect.delimiter
        except Exception:
            return None

if __name__ == "__main__":
    RAW_CSV = "backend/src/data/raw/wine_quality/winequality-white.csv"
    PROCESSED_CSV = "backend/src/data/processed/wine_quality/processed.csv"
    META_JSON = "backend/src/data/processed/wine_quality/meta.json"

    FEATURES = [
        "fixed acidity", "volatile acidity", "citric acid",
        "residual sugar", "chlorides", "free sulfur dioxide",
        "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"
    ]

    pre = DatasetPreprocessor(
        raw_csv_path=RAW_CSV,
        feature_names=FEATURES,
        id_column=None,                          # use row index as ID
        missing_policy="drop_row_if_any_missing" # safe default
    )
    processed_rows = pre.fit_transform()
    os.makedirs(os.path.dirname(PROCESSED_CSV), exist_ok=True)
    pre.save_processed(processed_rows, PROCESSED_CSV, META_JSON)

    print("=== Saved processed data ===")
    print(f"CSV : {PROCESSED_CSV}")
    print(f"META: {META_JSON}")
    print("\n=== Meta preview ===")
    pprint(pre.meta)
