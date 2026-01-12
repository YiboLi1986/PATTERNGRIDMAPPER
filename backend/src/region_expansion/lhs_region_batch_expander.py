# backend/src/expansion/lhs_region_batch_expander.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import Any, Dict, Callable, Optional, List, Iterable, Set, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from backend.src.region_expansion.lhs_region_expander import LHSRegionExpander
from backend.src.data_io.file_writer import FileWriter

Region = Set[Any]
GridSeedMap = Dict[str, Region]

class LHSRegionBatchExpander:
    """
    Batch orchestrator for running LHSRegionExpander across multiple grids.

    Responsibilities:
      - For each grid in rhs_mapping["grids"], build per-grid callbacks (scorer, fetch, propose)
        via user-provided factories.
      - Run expansion (optionally in parallel) to produce final regions and traces per grid.
      - Provide pure-save methods to persist results and flat indices via external FileWriter.

    Notes:
      - This class DOES NOT compute RHS or judge by itself; all metrics come from your factories.
      - Save methods ONLY persist given payloads; they never re-run expansion or scoring.
    """

    def __init__(
        self,
        *,
        scorer_factory: Callable[[str, Dict[str, Any]], Callable[[Iterable[Any]], Dict[str, Any]]],
        fetch_region_samples_factory: Callable[[str, Dict[str, Any]], Callable[[Region], Iterable[Any]]],
        propose_shell_factory: Callable[[str, Dict[str, Any]], Callable[[Region, Any], Region]],
        config_factory: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        num_workers: int = 1
    ) -> None:
        """
        Args:
            scorer_factory: (grid_id, grid_obj) -> scorer(sample_ids)->{"total_score": float, "components": {...}}
            fetch_region_samples_factory: (grid_id, grid_obj) -> fetch(region)->Sequence[sample_id]
            propose_shell_factory: (grid_id, grid_obj) -> propose_shell(region, direction)->Region
            config_factory: (grid_id, grid_obj) -> expander_config_dict  (optional)
            num_workers: >1 to parallelize over grids
        """
        self.scorer_factory = scorer_factory
        self.fetch_factory = fetch_region_samples_factory
        self.propose_factory = propose_shell_factory
        self.config_factory = config_factory or (lambda gid, gobj: {})
        self.num_workers = max(1, int(num_workers))

    # -------------------------- Public API --------------------------

    def run_all(
        self,
        rhs_mapping: Dict[str, Any],
        *,
        seed_regions: Optional[GridSeedMap] = None
    ) -> Dict[str, Any]:
        """
        Run expansion for all grids in rhs_mapping.

        Args:
            rhs_mapping: as produced by Step-2:
                {
                  "grids": {
                    "<grid_id>": {
                      "signature": "<sig>",
                      "cells": {"<cell_id>": { "sample_ids":[...], "rhs_rows":[...], ...}, ...}
                    }, ...
                  }
                }
            seed_regions: optional initial regions per grid:
                { "<grid_id>": set([cell_id, ...]), ... }
                If omitted for a grid, empty region will be used (expander's propose_shell must handle it).

        Returns:
            results:
            {
              "grids": {
                "<grid_id>": {
                  "signature": "<sig>",
                  "final_region": [cell_id, ...],
                  "trace": { ... LHSRegionExpander.trace ... }
                }, ...
              },
              "meta": {"n_grids": int}
            }
        """
        grids = rhs_mapping.get("grids", {})
        seeds = seed_regions or {}

        out: Dict[str, Any] = {"grids": {}, "meta": {"n_grids": len(grids)}}

        if self.num_workers == 1:
            # Sequential
            for gid, gobj in grids.items():
                out["grids"][gid] = self._run_one(gid, gobj, seeds.get(gid))
        else:
            # Parallel
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                fut2gid = {ex.submit(self._run_one, gid, gobj, seeds.get(gid)): gid
                           for gid, gobj in grids.items()}
                for fut in as_completed(fut2gid):
                    gid = fut2gid[fut]
                    out["grids"][gid] = fut.result()

        return out

    # -------------------------- Save API (pure save) --------------------------

    def save_results(
        self,
        results: Dict[str, Any],
        *,
        out_dir: str,
        file_writer: FileWriter,
        per_grid_files: bool = True,
        indent: int = 2,
        filename_all: str = "expansion_results.json",
        subdir_per_grid: str = "expansion_grids"
    ) -> None:
        """
        Persist expansion results via external FileWriter.

        Files:
          out_dir/
            ├── expansion_results.json            # when per_grid_files=False
            └── expansion_grids/<grid_id>.json    # when per_grid_files=True
        """
        if not hasattr(file_writer, "write_json"):
            raise TypeError("file_writer must provide write_json(data, path, indent=...)")

        if per_grid_files:
            base = os.path.join(out_dir, subdir_per_grid)
            for gid, payload in (results.get("grids") or {}).items():
                sig = payload.get("signature", str(gid))
                to_write = {
                    "grid_id": gid,
                    "signature": sig,
                    "final_region": list(payload.get("final_region", [])),
                    "trace": payload.get("trace", {})
                }
                fpath = os.path.join(base, f"{gid}.json")
                file_writer.write_json(to_write, fpath, indent=indent)
        else:
            fpath = os.path.join(out_dir, filename_all)
            file_writer.write_json(results, fpath, indent=indent)

    def save_flat_index(
        self,
        results: Dict[str, Any],
        *,
        out_dir: str,
        file_writer: FileWriter,
        flat_index_name: str = "expansion_flat_index.jsonl"
    ) -> None:
        """
        Write a small JSONL index for quick scanning:
          grid_id, signature, final_region_size, total_accepts, total_attempts, stopped_reason
        """
        if not hasattr(file_writer, "write_jsonl"):
            raise TypeError("file_writer must provide write_jsonl(records, path)")

        recs = list(self.iter_flat(results))
        fpath = os.path.join(out_dir, flat_index_name)
        file_writer.write_jsonl(recs, fpath)

    def iter_flat(self, results: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        """Yield flat records summarizing per-grid expansion outcome."""
        for gid, payload in (results.get("grids") or {}).items():
            sig = payload.get("signature", str(gid))
            trace = payload.get("trace", {}) or {}
            yield {
                "grid_id": gid,
                "signature": sig,
                "final_region_size": len(payload.get("final_region", [])),
                "total_accepts": trace.get("total_accepts"),
                "total_attempts": trace.get("total_attempts"),
                "stopped_reason": trace.get("stopped_reason")
            }

    # ------------------------- Internals -------------------------

    def _run_one(self, grid_id: str, grid_obj: Dict[str, Any], seed: Optional[Region]) -> Dict[str, Any]:
        """Build per-grid callbacks, run the expander, and capture outputs."""
        scorer = self.scorer_factory(grid_id, grid_obj)
        fetch = self.fetch_factory(grid_id, grid_obj)
        propose = self.propose_factory(grid_id, grid_obj)
        config = self.config_factory(grid_id, grid_obj) or {}

        expander = LHSRegionExpander(scorer, fetch, propose, config)
        final_region = expander.run(seed_region=set(seed or set()))
        return {
            "signature": grid_obj.get("signature", str(grid_id)),
            "final_region": list(final_region),
            "trace": expander.trace
        }
