import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from typing import List, Dict, Any, Optional, Set, Iterable, Callable

from backend.src.grid_partition.lhs_grid_batch_builder import LHSGridBatchBuilder
from backend.src.grid_partition.lhs_intervals_rhs_batch_view import LHSIntervalsRHSBatchBuilder
from backend.src.evaluation.Initial_rhs_cluster_batch_judge import InitialRHSClusterBatchJudge
from backend.src.evaluation.Initial_rhs_cluster_batch_judge import InitialRHSClusterBatchJudge
from backend.src.region_expansion.lhs_region_batch_expander import LHSRegionBatchExpander

from backend.src.data_io.file_writer import FileWriter
import datetime

class GridClusterPipeline:
    """
    High-level pipeline that orchestrates the workflow:
        Step-1: build packs → Step-2: map RHS → Step-3: judge & save”

    Currently only Step-1 is implemented.
    """

    def __init__(self):
        """
        Minimal initializer. 
        Future steps may add dependencies (mapper, judge).
        """
        pass

    # -------- Step-1 (build and save the packs) --------
    def step1_build_and_save_packs(
        self,
        processed_csv_path: str,
        meta_json_path: str,
        feature_names: List[str],
        many_dividers: List[List[int]],
        out_dir: str,
        min_count: int = 1,
        per_signature_files: bool = True,
        compact_cells: bool = True,
        save_flat_index: bool = True,
        indent: Optional[int] = 2
    ) -> Dict[str, Any]:
        """
        Step-1: Build packs for multiple divider signatures and save them to disk.
        - No prints.
        - Returns in-memory packs to be directly consumed by Step-2.

        Args:
            processed_csv_path: Path to processed dataset (CSV).
            meta_json_path: Path to meta.json with schema information.
            feature_names: Ordered list of LHS features.
            many_dividers: Divider signatures, e.g. [[3,3,3,3], [5,5,5,5], ...].
            out_dir: Directory to save grid packs.
            min_count: Minimum number of samples per cell.
            per_signature_files: Save one JSON per signature under cells/.
            compact_cells: Store compact cells (sample_ids) if supported.
            save_flat_index: Save flat index file in addition to packs.
            indent: JSON indentation for pretty printing.

        Returns:
            packs: In-memory dictionary of all built grids.
        """
        # 1) Build packs
        batch = LHSGridBatchBuilder(
            processed_csv_path=processed_csv_path,
            feature_names=feature_names,
            meta_json_path=meta_json_path,
            id_column=None
        )
        packs = batch.build_packs(many_dividers, min_count=min_count)

        # 2) Save packs
        os.makedirs(out_dir, exist_ok=True)
        batch.save_packs(
            packs,
            out_dir=out_dir,
            per_signature_files=per_signature_files,
            compact_cells=compact_cells,
            save_flat_index=save_flat_index,
            indent=indent
        )

        # 3) Return packs directly for Step-2
        return packs


    # -------- Step-2: map LHS -> RHS by cell (delegates to batch builder) --------
    def step2_map_rhs(
        self,
        packs: Dict[str, Any],
        mapper: Any,
        prefer_cell_sample_ids: bool = True,
        min_cell_count: int = 1,
        out_dir: Optional[str] = None, 
        save: bool = False,      
        per_signature_files: bool = True,
        save_flat_index: bool = True,
        indent: int = 2,
        file_writer: Optional[Any] = None         # expects FileWriter
    ) -> Dict[str, Any]:
        """
        Map RHS for all grids/cells in `packs` using a batch builder.

        Args:
            packs: Output from Step-1 (LHSGridBatchBuilder.build_packs).
            mapper: An instance of LHSIntervalsRHSView (or compatible).
            prefer_cell_sample_ids: If True and `sample_ids` exist, fetch RHS by IDs first.
            min_cell_count: Skip cells whose `count` in the pack is smaller than this.
            out_dir: Directory to save results if save=True.
            save: If True, persist rhs_mapping using FileWriter.
            per_signature_files: If True, write one file per grid under rhs_cells/.
            save_flat_index: If True, write rhs_flat_index.jsonl for quick scan.
            indent: JSON indent for save.
            file_writer: FileWriter instance for saving.

        Returns:
            rhs_mapping dict ready for Step-3.
        """
        rhs_batch = LHSIntervalsRHSBatchBuilder(
            mapper=mapper,
            prefer_cell_sample_ids=prefer_cell_sample_ids
        )
        rhs_mapping = rhs_batch.build_mapping(
            packs=packs,
            min_cell_count=min_cell_count
        )

        # Optional save
        if save:
            if not out_dir:
                raise ValueError("out_dir must be specified when save=True")
            if file_writer is None:
                raise ValueError("file_writer must be provided when save=True")
            rhs_batch.save_mapping(
                rhs_mapping,
                out_dir=out_dir,
                file_writer=file_writer,
                per_signature_files=per_signature_files,
                save_flat_index=save_flat_index,
                indent=indent
            )

        return rhs_mapping


    # -------- Step-3: batch judge and save --------
    def step3_judge_and_save(
        self,
        rhs_mapping: Dict[str, Any],
        *,
        batch_judge: InitialRHSClusterBatchJudge,   # typed for clarity
        rhs_type: str,
        out_dir: str,
        file_writer,                                # FileWriter instance
        schema: Optional[List[Dict[str, Any]]] = None,
        per_grid_files: bool = True,
        save_flat_index: bool = True,
        indent: int = 2
    ) -> Dict[str, Any]:
        """
        Step-3: Use InitialRHSClusterBatchJudge to judge all cells in rhs_mapping,
        then save results with FileWriter.

        Args:
            rhs_mapping: Output of step2_map_rhs (dict with grids->cells->rhs_rows).
            batch_judge: An instance of InitialRHSClusterBatchJudge.
            rhs_type: "categorical" | "continuous" | "multilabel" | "mixed".
            out_dir: Directory to save judged results.
            file_writer: FileWriter instance for persistence.
            schema: Optional schema for mixed rhs_type.
            per_grid_files: If True, save one JSON per grid.
            save_flat_index: If True, save a judged_flat_index.jsonl.
            indent: JSON indent for saving.

        Returns:
            The judged_mapping dict.
        """
        # 1) run batch judge
        judged_mapping = batch_judge.build_judged_mapping(
            rhs_mapping=rhs_mapping,
            rhs_type=rhs_type,
            schema=schema
        )

        # 2) save judged results
        batch_judge.save_judged_mapping(
            judged_mapping=judged_mapping,
            out_dir=out_dir,
            file_writer=file_writer,
            per_grid_files=per_grid_files,
            save_flat_index=save_flat_index,
            indent=indent
        )

        return judged_mapping


    # ---------- Step-4: expand -> enrich -> save ----------
    def step4_expand_and_save_one_shot(
        self,
        rhs_mapping: Dict[str, Any],
        *,
        # factories injected from outside (the expander will use them)
        scorer_factory: Callable[[str, Dict[str, Any]], Callable[[Iterable[int]], Dict[str, Any]]],
        fetch_region_samples_factory: Callable[[str, Dict[str, Any]], Callable[[Set[str]], Iterable[int]]],
        propose_shell_factory: Callable[[str, Dict[str, Any]], Callable[[Set[str], Any], Set[str]]],
        config_factory: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,

        # seeds from Step-3 (no judge here)
        filtered_grids: Optional[Dict[str, Any]] = None,
        judged_mapping: Optional[Dict[str, Any]] = None,
        seed_policy: str = "accepted_only",   # or "first_passed"

        # optional typing info for RHS payload (purely for metadata)
        rhs_type: Optional[str] = None,
        schema: Optional[List[Dict[str, Any]]] = None,

        # IO
        out_dir: str = "backend/src/output/expansion/default",
        file_writer: Optional[FileWriter] = None,
        per_grid_files: bool = True,
        save_flat_index: bool = True,
        indent: int = 2,

        # runtime
        num_workers: int = 1,

        # include LHS/Samples/RHS/objective in results
        enrich: bool = True
    ) -> Dict[str, Any]:
        """
        One-shot Step-4 using LHSRegionBatchExpander (NO InitialRHSClusterJudge at step-4).

        Flow:
          1) Build seed regions from Step-3 outputs (filtered_grids or judged_mapping).
          2) Subset rhs_mapping to seeded grids only (data base comes from Step-2).
          3) Create and run the batch expander (objective/score comes from scorer_factory).
          4) (Optional) Enrich each grid with:
             - Detailed LHS intervals (lhs_cells_detail) for the final region
             - Deduped sample IDs (samples.ids)
             - Aligned RHS rows (rhs.rows) corresponding to the IDs
             - Final objective recomputed via the SAME scorer (plus best_score from trace)
          5) Persist per-grid files and a flat index (pure save, no prints).
        """
        if file_writer is None:
            raise ValueError("file_writer is required")

        # 1) Build seeds strictly from Step-3 outputs
        if filtered_grids is not None:
            seed_regions = self._seeds_from_filtered_grids(filtered_grids)
        else:
            seed_regions = self._derive_seed_regions_from_judged(
                judged_mapping=judged_mapping,
                policy=seed_policy
            )
        if not seed_regions:
            return {"grids": {}, "meta": {"n_grids": 0, "reason": "no_seed_regions"}}

        # 2) Restrict rhs_mapping to grids that actually have seeds
        sub_mapping = self._subset_rhs_mapping(rhs_mapping, set(seed_regions.keys()))

        # 3) Create the batch expander from factories
        batch_expander = LHSRegionBatchExpander(
            scorer_factory=scorer_factory,
            fetch_region_samples_factory=fetch_region_samples_factory,
            propose_shell_factory=propose_shell_factory,
            config_factory=(config_factory or (lambda gid, gobj: {})),
            num_workers=num_workers
        )

        # 4) Run expansion in batch
        results = batch_expander.run_all(
            rhs_mapping=sub_mapping,
            seed_regions=seed_regions,
            restrict_to=set(seed_regions.keys())
        )

        # 5) Enrich WITHOUT Judge: add LHS intervals, sample ids, RHS rows, objective (from scorer)
        if enrich:
            for gid, gout in list(results.get("grids", {}).items()):
                gsrc = sub_mapping["grids"].get(gid, {})
                cells_src = gsrc.get("cells", {}) or {}

                # 5.1 Collect detailed LHS intervals for final_region
                final_cells = list(map(str, gout.get("final_region", []) or []))
                lhs_cells_detail: Dict[str, Any] = {}
                for cid in final_cells:
                    c = cells_src.get(cid, {})
                    if "intervals" in c:
                        lhs_cells_detail[cid] = {
                            "intervals": c.get("intervals", []),
                            "count_in_grid": int(c.get("count_in_grid", c.get("count", 0)))
                        }

                # 5.2 Deduplicate sample IDs and align RHS rows to the ID order
                seen, ids, rows = set(), [], []
                for cid in final_cells:
                    c = cells_src.get(cid, {})
                    sids = c.get("sample_ids", []) or []
                    rrows = c.get("rhs_rows", []) or []
                    # zip ensures alignment per-cell; duplicates removed across-cells
                    for sid, r in zip(sids, rrows):
                        si = int(sid)
                        if si not in seen:
                            seen.add(si)
                            ids.append(si)
                            rows.append(r if isinstance(r, list) else [r])

                # 5.3 Final objective via the SAME scorer used in expansion
                scorer = scorer_factory(gid, gsrc)     # scorer(sample_ids) -> {total_score, components}
                objective = scorer(ids) or {}
                # Keep best optimizer trace as reference
                best_score_trace = float(gout.get("trace", {}).get("best_score", float("nan")))
                objective = dict(objective)
                objective.setdefault("total_score_best_trace", best_score_trace)

                # 5.4 Attach enrichment to the grid result
                gout["lhs_cells_detail"] = lhs_cells_detail
                gout["samples"] = {"ids": ids, "n": len(ids)}
                gout["rhs"] = {"type": rhs_type, "schema": schema, "rows": rows}
                gout["cluster_eval"] = {
                    "judge": None,            # no Judge at step-4
                    "objective": objective    # scorer's final score & components
                }
                gout.setdefault("signature", gsrc.get("signature", ""))

        # 6) Meta & save artifacts
        results.setdefault("meta", {})
        results["meta"].update({
            "n_grids": len(results.get("grids", {})),
            "rhs_type": rhs_type,
            "version": "expansion.v1",
            "created_at": datetime.datetime.utcnow().isoformat() + "Z"
        })

        os.makedirs(out_dir, exist_ok=True)
        batch_expander.save_results(
            results=results,
            out_dir=out_dir,
            file_writer=file_writer,
            per_grid_files=per_grid_files,
            indent=indent
        )
        if save_flat_index:
            batch_expander.save_flat_index(
                results=results,
                out_dir=out_dir,
                file_writer=file_writer
            )

        return results

    # ----------------- helpers used by Step-4 -----------------
    @staticmethod
    def _seeds_from_filtered_grids(filtered_grids: Dict[str, Any]) -> Dict[str, Set[Any]]:
        """Preferred: use Step-3 filtered payload; support accepted_cells or judge.pass=True."""
        seeds: Dict[str, Set[Any]] = {}
        for gid, payload in (filtered_grids or {}).items():
            if "accepted_cells" in payload:
                cids = list((payload.get("accepted_cells") or {}).keys())
                if cids:
                    seeds[str(gid)] = set(map(str, cids))
                continue
            cells = payload.get("cells", {}) or {}
            passed = [cid for cid, c in cells.items() if (c.get("judge") or {}).get("pass", False)]
            if passed:
                seeds[str(gid)] = set(map(str, passed))
        return seeds

    @staticmethod
    def _derive_seed_regions_from_judged(
        judged_mapping: Optional[Dict[str, Any]],
        policy: str = "accepted_only"
    ) -> Dict[str, Set[Any]]:
        """Fallback: derive seeds from judged_mapping when filtered_grids not provided."""
        seeds: Dict[str, Set[Any]] = {}
        if not judged_mapping:
            return seeds
        grids = judged_mapping.get("grids", {}) or {}
        for gid, g in grids.items():
            cells = g.get("cells", {}) or {}
            passed = [str(cid) for cid, c in cells.items() if (c.get("judge") or {}).get("pass", False)]
            if not passed:
                continue
            if policy == "first_passed":
                cid = sorted(passed, key=lambda x: (len(x), x))[0]
                seeds[str(gid)] = {cid}
            else:
                seeds[str(gid)] = set(passed)
        return seeds

    @staticmethod
    def _subset_rhs_mapping(rhs_mapping: Dict[str, Any], grid_ids: Set[str]) -> Dict[str, Any]:
        """Return a shallow copy of rhs_mapping containing only selected grid_ids."""
        sub: Dict[str, Any] = {"grids": {}}
        grids = rhs_mapping.get("grids", {}) or {}
        for gid in grid_ids:
            if gid in grids:
                sub["grids"][gid] = grids[gid]
        return sub


if __name__ == "__main__":
    # --- Minimal smoke test for Step-1 only (build + save) ---
    # Paths and config (adjust to your env if needed)
    PROCESSED = "backend/src/data/processed/wine_quality/processed.csv"
    META = "backend/src/data/processed/wine_quality/meta.json"
    FEATURES = ["alcohol", "density", "residual sugar", "pH"]

    MANY = [
        [3, 3, 3, 3],
        [5, 5, 5, 5],
        [7, 7, 7, 7],
    ]

    OUT_DIR = "backend/src/output/grid_packs/wine_white"

    # Run Step-1 via pipeline: build packs and save artifacts to OUT_DIR
    pipeline = GridClusterPipeline()
    _ = pipeline.step1_build_and_save_packs(
        processed_csv_path=PROCESSED,
        meta_json_path=META,
        feature_names=FEATURES,
        many_dividers=MANY,
        out_dir=OUT_DIR,
        min_count=3,
        per_signature_files=True,   # write cells/<signature>.json
        compact_cells=True,         # store sample_ids instead of full values if supported
        save_flat_index=True,       # write flat index jsonl/json
        indent=2
    )

    # Minimal confirmation (no verbose prints)
    print(f"[OK] Step-1 completed. Files saved under: {OUT_DIR}")