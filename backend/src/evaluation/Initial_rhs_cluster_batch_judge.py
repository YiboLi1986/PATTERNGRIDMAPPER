import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Dict, Any, List, Optional, Iterable

from backend.src.evaluation.initial_rhs_cluster_judge import InitialRHSClusterJudge
from backend.src.data_io.file_writer import FileWriter


class InitialRHSClusterBatchJudge:
    """
    Batch judge runner over Step-2 rhs_mapping.

    Responsibilities:
      - Consume rhs_mapping (multiple grids, multiple cells)
      - For each cell, call InitialRHSClusterJudge.judge(rhs_rows, rhs_type, schema)
      - Return a "judged_mapping" structure (no filtering inside this class)
      - Provide save_judged_mapping(...) that ONLY persists (no extra judging)
    """

    def __init__(self, judge: InitialRHSClusterJudge):
        """
        Args:
            judge: An instance of InitialRHSClusterJudge (algorithm-only)
        """
        self.judge = judge

    # ---------- Public API ----------
    def build_judged_mapping(
        self,
        rhs_mapping: Dict[str, Any],
        *,
        rhs_type: str,                               # "categorical" | "continuous" | "multilabel" | "mixed"
        schema: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Produce a judged_mapping by evaluating each cell in rhs_mapping using judge.judge(...).

        Input rhs_mapping contract (from Step-2):
        {
          "grids": {
            "<grid_id>": {
              "signature": "<sig>",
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

        Output judged_mapping (no filtering):
        {
          "grids": {
            "<grid_id>": {
              "signature": "<sig>",
              "cells": {
                "<cell_id>": {
                  "intervals": [...],
                  "sample_ids": [...],
                  "count_in_grid": <int>,
                  "judge": {"pass": bool, "score": float, "reason": str, "n": int, "detail": {...}}
                }, ...
              }
            }, ...
          },
          "meta": {
            "rhs_type": rhs_type
          }
        }
        """
        out: Dict[str, Any] = {"grids": {}, "meta": {"rhs_type": rhs_type}}
        grids = rhs_mapping.get("grids", {})

        for grid_id, g in grids.items():
            sig = g.get("signature", str(grid_id))
            cells = g.get("cells", {})
            judged_cells: Dict[str, Any] = {}

            for cell_id, cell in cells.items():
                rhs_rows = cell.get("rhs_rows", []) or []
                result = self.judge.judge(rhs_rows, rhs_type=rhs_type, schema=schema)

                judged_cells[str(cell_id)] = {
                    "intervals": cell.get("intervals", []),
                    "sample_ids": cell.get("sample_ids", []),
                    "count_in_grid": cell.get("count_in_grid", 0),
                    "judge": result
                }

            out["grids"][str(grid_id)] = {
                "signature": str(sig),
                "cells": judged_cells
            }

        return out

    def save_judged_mapping(
        self,
        judged_mapping: Dict[str, Any],
        *,
        out_dir: str,
        file_writer: FileWriter,
        per_grid_files: bool = True,
        save_flat_index: bool = True,
        indent: int = 2,
        filename_all: str = "judged_mapping.json",
        subdir_per_grid: str = "judged_grids",
        flat_index_name: str = "judged_flat_index.jsonl"
    ) -> None:
        """
        Persist a judged_mapping using external FileWriter.
        This method DOES NOT call judge(); it ONLY saves the given payload.

        Files:
          out_dir/
            ├── judged_mapping.json                # when per_grid_files=False
            ├── judged_grids/<grid_id>.json        # when per_grid_files=True
            └── judged_flat_index.jsonl            # when save_flat_index=True
        """
        if not hasattr(file_writer, "write_json"):
            raise TypeError("file_writer must provide write_json(data, path, indent=...)")

        if per_grid_files:
            base = os.path.join(out_dir, subdir_per_grid)
            for grid_id, g in (judged_mapping.get("grids") or {}).items():
                payload = {
                    "grid_id": grid_id,
                    "signature": g.get("signature", str(grid_id)),
                    "cells": g.get("cells", {}),
                    "meta": judged_mapping.get("meta", {})
                }
                path = os.path.join(base, f"{grid_id}.json")
                file_writer.write_json(payload, path, indent=indent)
        else:
            # Save one big file
            path = os.path.join(out_dir, filename_all)
            file_writer.write_json(judged_mapping, path, indent=indent)

        if save_flat_index:
            if not hasattr(file_writer, "write_jsonl"):
                raise TypeError("file_writer must provide write_jsonl(records, path)")
            path = os.path.join(out_dir, flat_index_name)
            file_writer.write_jsonl(self.iter_flat(judged_mapping), path)

    def iter_flat(self, judged_mapping: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        """
        Yield a flat view of judged_mapping for JSONL indexing:
          - No full rhs_rows in flat records
          - Includes minimal judge fields for quick scanning
        """
        grids = judged_mapping.get("grids", {})
        rhs_type = (judged_mapping.get("meta") or {}).get("rhs_type")
        for grid_id, g in grids.items():
            sig = g.get("signature", str(grid_id))
            cells = g.get("cells", {})
            for cell_id, c in cells.items():
                j = c.get("judge", {}) or {}
                yield {
                    "grid_id": grid_id,
                    "signature": sig,
                    "cell_id": cell_id,
                    "count_in_grid": c.get("count_in_grid", 0),
                    "rhs_type": rhs_type,
                    "pass": j.get("pass", False),
                    "score": j.get("score", None),
                    "reason": j.get("reason", None),
                    "n": j.get("n", None)
                }