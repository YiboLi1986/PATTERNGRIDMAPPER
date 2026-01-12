import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Dict, List, Tuple, Iterable

from backend.src.grid_partition.lhs_intervals_rhs_view import LHSIntervalsRHSView
from backend.src.data_io.file_writer import FileWriter


class LHSIntervalsRHSBatchBuilder:
    """
    Batch builder for Step-2: map LHS grids/cells to RHS rows.
    - Mirrors the style of LHSGridBatchBuilder.
    - Internally delegates fetching to LHSIntervalsRHSView (mapper).
    - Produces a rhs_mapping structure that Step-3 can consume directly.
    """

    def __init__(
        self,
        *,
        mapper: LHSIntervalsRHSView,
        prefer_cell_sample_ids: bool = True,
        chunk_size: int = 512
    ):
        """
        Args:
            mapper: Existing LHSIntervalsRHSView instance.
            prefer_cell_sample_ids: If a cell has sample_ids in packs, fetch RHS by IDs first.
            chunk_size: Reserved for future chunked fetching by IDs (if needed).
        """
        self.mapper = mapper
        self.prefer_cell_sample_ids = bool(prefer_cell_sample_ids)
        self.chunk_size = int(chunk_size)

    # ---------- Public API ----------
    def build_mapping(
        self,
        packs: Dict[str, Any],
        min_cell_count: int = 1
    ) -> Dict[str, Any]:
        """
        Build rhs_mapping from Step-1 packs.

        Returns:
            {
              "grids": {
                "<grid_id>": {
                  "signature": "<signature>",
                  "cells": {
                    "<cell_id>": {
                      "intervals": [[low, high], ...],
                      "sample_ids": [...],
                      "rhs_rows":   [[...], ...],
                      "count_in_grid": <int>
                    }, ...
                  }
                }, ...
              }
            }
        """
        out: Dict[str, Any] = {"grids": {}}

        for signature, grid_obj in packs.items():
            grid_id = grid_obj.get("grid_id") or grid_obj.get("signature") or str(signature)
            cells = grid_obj.get("cells", {})
            mapped_cells: Dict[str, Any] = {}

            for cell_id, cell in cells.items():
                count_in_grid = int(cell.get("count", 0))
                if count_in_grid < min_cell_count:
                    continue

                intervals = self._normalize_intervals(cell.get("intervals", []))
                sample_ids: List[int] = list(cell.get("sample_ids", [])) if self.prefer_cell_sample_ids else []

                rhs_rows: List[List[Any]] = []
                if sample_ids and hasattr(self.mapper, "fetch_rhs_by_ids"):
                    # Fast path by IDs
                    rhs_rows = self.mapper.fetch_rhs_by_ids(sample_ids) or []
                    # Fallback by intervals if ID fetch unexpectedly empty
                    if not rhs_rows:
                        matched_ids, rhs_rows = self.mapper.query(intervals=intervals, cat_constraints=None)
                        sample_ids = [int(x) for x in matched_ids] if matched_ids else []
                else:
                    matched_ids, rhs_rows = self.mapper.query(intervals=intervals, cat_constraints=None)
                    sample_ids = [int(x) for x in matched_ids] if matched_ids else []

                if not sample_ids:
                    continue

                mapped_cells[str(cell_id)] = {
                    "intervals": intervals,
                    "sample_ids": sample_ids,
                    "rhs_rows": rhs_rows or [],
                    "count_in_grid": count_in_grid
                }

            out["grids"][str(grid_id)] = {
                "signature": str(signature),
                "cells": mapped_cells
            }

        return out

    def save_mapping(
        self,
        rhs_mapping: Dict[str, Any],
        *,
        out_dir: str,
        file_writer: FileWriter,
        per_signature_files: bool = True,
        save_flat_index: bool = True,
        indent: int = 2
    ) -> None:
        """
        Persist rhs_mapping with the given FileWriter (no judging here).

        Files:
          out_dir/
            ├── rhs_mapping.json                 # only when per_signature_files=False
            ├── rhs_cells/<grid_id>.json         # when per_signature_files=True
            └── rhs_flat_index.jsonl             # when save_flat_index=True
        """
        if not hasattr(file_writer, "write_json"):
            raise TypeError("file_writer must provide write_json(data, path, indent=...)")

        if per_signature_files:
            # Save one file per grid under rhs_cells/
            base = os.path.join(out_dir, "rhs_cells")
            for grid_id, g in (rhs_mapping.get("grids") or {}).items():
                payload = {
                    "grid_id": grid_id,
                    "signature": g.get("signature", str(grid_id)),
                    "cells": g.get("cells", {})
                }
                path = os.path.join(base, f"{grid_id}.json")
                file_writer.write_json(payload, path, indent=indent)
        else:
            # Save one big file
            path = os.path.join(out_dir, "rhs_mapping.json")
            file_writer.write_json(rhs_mapping, path, indent=indent)

        if save_flat_index:
            # Flatten to JSONL for quick scanning/debug
            if not hasattr(file_writer, "write_jsonl"):
                raise TypeError("file_writer must provide write_jsonl(records, path)")
            flat_records = list(self.iter_flat(rhs_mapping))
            path = os.path.join(out_dir, "rhs_flat_index.jsonl")
            file_writer.write_jsonl(flat_records, path)

    def iter_flat(self, rhs_mapping: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        """
        Yield a flat view of rhs_mapping for quick indexing or JSONL writing.
        Each record contains basic identifiers and sizes only (no full rhs_rows).
        """
        grids = rhs_mapping.get("grids", {})
        for grid_id, g in grids.items():
            sig = g.get("signature", str(grid_id))
            cells = g.get("cells", {})
            for cell_id, c in cells.items():
                yield {
                    "grid_id": grid_id,
                    "signature": sig,
                    "cell_id": cell_id,
                    "n_samples": len(c.get("sample_ids", [])),
                    "n_rhs_rows": len(c.get("rhs_rows", [])),
                    "count_in_grid": c.get("count_in_grid", 0)
                }

    # ---------- Internals ----------
    @staticmethod
    def _normalize_intervals(intervals: Iterable[Iterable[float]]) -> List[Tuple[float, float]]:
        """Ensure intervals are List[Tuple[low, high]]"""
        outs: List[Tuple[float, float]] = []
        for it in intervals or []:
            outs.append((float(it[0]), float(it[1])))
        return outs
