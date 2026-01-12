import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Dict, List, Optional, Iterable, Tuple
from datetime import datetime

from backend.src.grid_partition.lhs_grid_cell_builder import LHSGridCellBuilder
from backend.src.data_io.file_writer import FileWriter


class LHSGridBatchBuilder:
    """
    Batch wrapper around LHSGridCellBuilder to handle multiple divider sets and
    normalize outputs for downstream pipeline (judging / expansion).

    Responsibilities:
      - Build cells for multiple divider configurations at once
      - Remove empty / too-small cells (min_count gate only; do not rank/select densest here)
      - Normalize outputs to a common "pack" format per divider signature
      - Provide helpers for downstream:
          * iter_flat(packs): iterate flattened cells
          * cell_to_view_query(cell): convert a cell to (numeric_intervals, cat_eq)
          * summarize_packs(packs): simple per-signature summary
          * make_flat_index(packs): lightweight row-wise index across all signatures
          * save_packs(packs, out_dir, ...): persist packs/summary/index to disk

    Output "pack" schema (per divider signature) — SAME as earlier version:
      packs[sig] = {
        "signature": str,              # e.g. "d5-5-5-5"
        "dividers": List[int],         # the divider vector
        "feature_order": List[str],    # consistent feature order
        "n_rows": int,                 # total processed rows
        "cells": {                     # non-empty cells only (after min_count filter)
          cell_id: {
            "cell_id": str,            # e.g. "2_3_1@d5-5-5"
            "feature_bins": {feature: {...}},  # per-feature bin metadata
            "samples": [{"id": "...", "values": {...}}],
            "count": int
          },
          ...
        }
      }

    Notes:
      - No "densest top-k" inside this class by design; do ranking/judging outside.
      - Use cell_to_view_query(...) to feed LHSIntervalsRHSView directly.
    """

    def __init__(
        self,
        *,
        processed_csv_path: str,
        feature_names: List[str],
        meta_json_path: Optional[str] = None,
        id_column: Optional[str] = None
    ) -> None:
        self.feature_names = list(feature_names)
        self.builder = LHSGridCellBuilder(
            processed_csv_path=processed_csv_path,
            feature_names=self.feature_names,
            meta_json_path=meta_json_path,
            id_column=id_column
        )
        self.n_rows = len(self.builder.rows)

    # ---------------- Core API ----------------

    def build_packs(
        self,
        many_dividers: List[List[int]],
        *,
        min_count: int = 1
    ) -> Dict[str, Dict[str, Any]]:
        """
        Build cell packs for multiple divider vectors.

        Args:
          many_dividers: list of divider vectors, e.g. [[3,3,3,3], [5,5,5,5], ...]
          min_count: drop cells whose sample count < min_count

        Returns:
          packs: dict from signature -> pack (schema unchanged from earlier version)
        """
        packs: Dict[str, Dict[str, Any]] = {}

        for divs in many_dividers:
            cells = self.builder.build_cells_for_dividers(divs)
            if cells:
                sig = next(iter(cells)).split("@")[1]
            else:
                # fallback signature when empty
                sig = "d" + "-".join(str(int(x)) for x in divs)

            # filter by min_count (safety; builder already returns non-empty cells)
            if min_count > 1:
                cells = {cid: c for cid, c in cells.items() if int(c.get("count", 0)) >= min_count}

            packs[sig] = {
                "signature": sig,
                "dividers": list(divs),
                "feature_order": list(self.feature_names),
                "n_rows": self.n_rows,
                "cells": cells
            }

        return packs

    # ---------------- Helpers for downstream ----------------

    def iter_flat(self, packs: Dict[str, Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
        """
        Flatten cells across all signatures.

        Yields rows:
          {
            "signature": str,
            "dividers": List[int],
            "cell_id": str,
            "count": int,
            "feature_bins": Dict[str, Any],
            "sample_ids": List[Any],         # ids only (values removed to keep light)
          }
        """
        for sig, pack in packs.items():
            divs = pack["dividers"]
            for cid, cell in pack["cells"].items():
                sample_ids = [s["id"] for s in cell.get("samples", [])]
                yield {
                    "signature": sig,
                    "dividers": list(divs),
                    "cell_id": cid,
                    "count": int(cell.get("count", 0)),
                    "feature_bins": cell.get("feature_bins", {}),
                    "sample_ids": sample_ids,
                }

    def cell_to_view_query(
        self,
        cell: Dict[str, Any]
    ) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
        """
        Convert a cell's feature_bins into (numeric_intervals, cat_eq) for LHSIntervalsRHSView.
        - numeric_intervals: ordered by self.feature_names, using [low, high) per numeric dim
        - cat_eq: equality/membership constraints for categorical dims

        Raises:
          ValueError if the cell misses any required feature bin.
        """
        feature_bins = cell.get("feature_bins", {})
        numeric_intervals: List[Tuple[float, float]] = []
        cat_eq: Dict[str, Any] = {}

        for f in self.feature_names:
            meta = feature_bins.get(f)
            if meta is None:
                raise ValueError(f"Cell lacks bin metadata for feature {f!r}")

            t = meta.get("type", "numeric")
            if t == "numeric":
                rng = meta.get("range")
                if not rng or len(rng) != 2:
                    raise ValueError(f"Numeric bin for feature {f!r} has invalid range: {rng}")
                low, high = float(rng[0]), float(rng[1])
                numeric_intervals.append((low, high))
            else:
                # categorical: exact equality by default
                cat = meta.get("category")
                if cat is not None:
                    cat_eq[f] = cat

        return numeric_intervals, cat_eq

    def get_feature_min_max(self) -> Dict[str, Dict[str, Optional[float]]]:
        """Proxy to underlying builder.get_feature_min_max()."""
        return self.builder.get_feature_min_max()

    # ---------------- Summaries / Index / Persistence ----------------

    def summarize_packs(self, packs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Return per-signature summary including coverage and basic stats.
        """
        summary: Dict[str, Dict[str, Any]] = {}
        for sig, pack in packs.items():
            cells = pack.get("cells", {})
            counts = [int(c.get("count", 0)) for c in cells.values()]
            covered = sum(counts)
            n_cells = len(counts)
            n_rows = int(pack.get("n_rows", 0))
            summary[sig] = {
                "signature": sig,
                "dividers": list(pack.get("dividers", [])),
                "n_rows": n_rows,
                "n_non_empty_cells": n_cells,
                "covered": covered,
                "coverage_ratio": (covered / n_rows) if n_rows > 0 else 0.0,
                "max_count": max(counts) if counts else 0,
            }
        return summary

    def make_flat_index(
        self,
        packs: Dict[str, Dict[str, Any]],
        *,
        include_bins: bool = False,
        compact_samples: bool = True
    ) -> Iterable[Dict[str, Any]]:
        """
        Yield a flat, lightweight index of cells across all signatures.

        include_bins: whether to include feature_bins (larger payload)
        compact_samples: when True, only keep sample_ids (drop values)
        """
        for sig, pack in packs.items():
            divs = pack["dividers"]
            for cid, cell in pack["cells"].items():
                row: Dict[str, Any] = {
                    "signature": sig,
                    "dividers": list(divs),
                    "cell_id": cid,
                    "count": int(cell.get("count", 0)),
                }
                if compact_samples:
                    row["sample_ids"] = [s["id"] for s in cell.get("samples", [])]
                else:
                    row["samples"] = cell.get("samples", [])
                if include_bins:
                    row["feature_bins"] = cell.get("feature_bins", {})
                yield row

    def save_packs(
        self,
        packs: Dict[str, Dict[str, Any]],
        out_dir: str,
        *,
        per_signature_files: bool = True,
        compact_cells: bool = True,
        save_flat_index: bool = True,
        indent: int = 2
    ) -> None:
        """
        Persist packs to disk for future inspection.

        Files written under out_dir:
          - packs_summary.json
          - cells/<signature>.json (or packs_all.json if per_signature_files=False)
          - flat_index.jsonl (optional; requires FileWriter.write_jsonl)

        per_signature_files: write one cells file per signature under out_dir/cells/
        compact_cells: store only {cell_id, count, sample_ids, feature_bins} for smaller size
        save_flat_index: also write a flat JSONL index for quick scanning
        """
        # 1) write overall summary
        ts = datetime.now().isoformat(timespec="seconds")
        feature_order = packs[next(iter(packs))]["feature_order"] if packs else list(self.feature_names)
        summary_payload = {
            "created_at": ts,
            "feature_order": feature_order,
            "signatures": self.summarize_packs(packs),
        }
        FileWriter.write_json(summary_payload, os.path.join(out_dir, "packs_summary.json"), indent=indent)

        # 2) write cells
        cells_root = os.path.join(out_dir, "cells")
        if per_signature_files:
            for sig, pack in packs.items():
                data: Dict[str, Any] = {}
                for cid, cell in pack["cells"].items():
                    if compact_cells:
                        data[cid] = {
                            "cell_id": cid,
                            "count": int(cell.get("count", 0)),
                            "feature_bins": cell.get("feature_bins", {}),
                            "sample_ids": [s["id"] for s in cell.get("samples", [])],
                        }
                    else:
                        data[cid] = cell
                FileWriter.write_json(data, os.path.join(cells_root, f"{sig}.json"), indent=indent)
        else:
            joined: Dict[str, Any] = {}
            for sig, pack in packs.items():
                joined[sig] = {
                    "dividers": pack["dividers"],
                    "cells": {}
                }
                for cid, cell in pack["cells"].items():
                    if compact_cells:
                        joined[sig]["cells"][cid] = {
                            "cell_id": cid,
                            "count": int(cell.get("count", 0)),
                            "feature_bins": cell.get("feature_bins", {}),
                            "sample_ids": [s["id"] for s in cell.get("samples", [])],
                        }
                    else:
                        joined[sig]["cells"][cid] = cell
            FileWriter.write_json(joined, os.path.join(out_dir, "packs_all.json"), indent=indent)

        # 3) write flat index (JSONL)
        if save_flat_index:
            # If your FileWriter already has write_jsonl, this will work; otherwise add it as discussed.
            flat_path = os.path.join(out_dir, "flat_index.jsonl")
            if hasattr(FileWriter, "write_jsonl"):
                FileWriter.write_jsonl(self.make_flat_index(packs, include_bins=False, compact_samples=True), flat_path)
            else:
                # Minimal fallback: write as a single JSON (not line-delimited)
                FileWriter.write_json(list(self.make_flat_index(packs, include_bins=False, compact_samples=True)),
                                      flat_path.replace(".jsonl", ".json"),
                                      indent=0)

if __name__ == "__main__":
    PROCESSED = "backend/src/data/processed/wine_quality/processed.csv"
    META = "backend/src/data/processed/wine_quality/meta.json"
    FEATURES = ["alcohol", "density", "residual sugar", "pH"]

    MANY = [
        [3, 3, 3, 3],
        [5, 5, 5, 5],
        [7, 7, 7, 7],
    ]

    batch = LHSGridBatchBuilder(
        processed_csv_path=PROCESSED,
        feature_names=FEATURES,
        meta_json_path=META,
        id_column=None
    )

    packs = batch.build_packs(MANY, min_count=3)

    # --- keep your existing prints unchanged ---
    print("=== divider signatures built ===")
    for sig in packs.keys():
        print("  ", sig, "cells:", len(packs[sig]["cells"]))

    print("\n=== flat view head ===")
    for i, row in enumerate(batch.iter_flat(packs)):
        if i >= 5:
            break
        print(row["signature"], row["cell_id"], "count=", row["count"])

    any_sig = next(iter(packs))
    any_cell = next(iter(packs[any_sig]["cells"].values()))
    intervals, cat_eq = batch.cell_to_view_query(any_cell)
    print("\nIntervals:", intervals)
    print("CatEq:", cat_eq)

    # --- OPTIONAL: save packs & quick summary for later review ---
    # If FileWriter has write_jsonl(), a JSONL flat index will also be written.
    OUT_DIR = "backend/src/output/grid_packs/wine_white"
    batch.save_packs(
        packs,
        out_dir=OUT_DIR,
        per_signature_files=True,     # write cells/<signature>.json
        compact_cells=True,           # store sample_ids instead of full values
        save_flat_index=True,         # requires FileWriter.write_jsonl; else falls back to a .json
        indent=2
    )

    # Print a concise per-signature summary (coverage etc.)
    print("\n=== per-signature summary ===")
    summary = batch.summarize_packs(packs)
    for sig, s in summary.items():
        print(f"{sig}: non_empty={s['n_non_empty_cells']}, "
              f"covered={s['covered']}/{s['n_rows']} "
              f"({s['coverage_ratio']:.1%}), max_count={s['max_count']}")
