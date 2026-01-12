import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import math
from typing import List, Sequence, Union, Optional, Dict, Tuple, Any

class RHSClusterScorer:
    """
    Computes a static clustering quality score for a *single* set of RHS values.
    Optionally returns detailed component scores/metrics for interpretability.

    Supported rhs_type:
        - "categorical": single discrete label per sample, e.g. [["A"], ["B"], ...]
            Score = -Entropy (higher is better → more concentrated)
        - "continuous": single numeric value per sample, e.g. [[1.2], [0.8], ...]
            Score = -Variance (higher is better → lower variance)
        - "multilabel": binary/multi-dim vector per sample, e.g. [[1,0,1], ...]
            Score = Avg Jaccard similarity (higher is better)
        - "mixed": heterogeneous RHS with a schema that partitions columns by type,
            then normalizes and combines per-block scores into [0,1] by weights.

    Notes:
        - All inputs use List[List[...]] format to keep a unified interface.
        - For multilabel, vectors should be same length; non-zero values are treated as 1.
        - Mixed mode requires a schema describing blocks:
            schema = [
              {"type":"categorical", "indices":[0],      "weight":1.0},
              {"type":"continuous",  "indices":[1,2],    "weight":1.0},  # multi-d continuous block
              {"type":"multilabel",  "indices":[3,4,5],  "weight":1.0},
            ]
    """

    def __init__(self, rhs_type: str = "categorical"):
        """
        Args:
            rhs_type (str): One of {"categorical", "continuous", "multilabel", "mixed"}.
        """
        self.rhs_type = rhs_type

    # ---------- Public API ----------

    def quality(
        self,
        rhs_values: List[List[Union[str, float, int]]],
        *,
        schema: Optional[List[Dict]] = None,
        ref_var: Optional[float] = None,
        ref_disp: Optional[float] = None,
        return_detail: bool = False
    ) -> Union[float, Tuple[float, Dict[str, Any]]]:
        """
        Computes the static quality score for the given RHS values.
        If return_detail=True, also returns a structured dict of component scores/metrics.

        Args:
            rhs_values (List[List]): RHS values of a single cell/region.
            schema (List[Dict], optional): Required when rhs_type == "mixed".
            ref_var (float, optional): Reference variance scale for mapping to [0,1].
            ref_disp (float, optional): Reference dispersion scale for mapping to [0,1].
            return_detail (bool): If True, returns (score, detail_dict).

        Returns:
            float or (float, dict): overall score, and optional details.
        """
        if not rhs_values:
            return (0.0, self._empty_detail()) if return_detail else 0.0

        if self.rhs_type == "categorical":
            labels = [v[0] for v in rhs_values]
            H = self._entropy(labels)
            score = -H
            if not return_detail:
                return score
            detail = {
                "type": "categorical",
                "score": score,
                "raw": {
                    "entropy": H,
                    "gini": self._gini(labels),
                    "purity": self._purity(labels),
                    "counts": self._counts(labels),
                    "n": len(labels)
                }
            }
            return score, detail

        elif self.rhs_type == "continuous":
            vals = [float(v[0]) for v in rhs_values]
            var = self._variance_1d(vals)
            score = -var
            if not return_detail:
                return score
            detail = {
                "type": "continuous",
                "score": score,
                "raw": {
                    "variance": var,
                    "mean": sum(vals) / len(vals),
                    "mad": self._mad(vals),
                    "n": len(vals)
                }
            }
            return score, detail

        elif self.rhs_type == "multilabel":
            bin_vals = [[int(x != 0) for x in v] for v in rhs_values]
            jac = self._avg_jaccard(bin_vals)
            score = jac
            if not return_detail:
                return score
            detail = {
                "type": "multilabel",
                "score": score,
                "raw": {
                    "avg_jaccard": jac,
                    "pairs": max(0, len(bin_vals) * (len(bin_vals) - 1) // 2),
                    "dim": len(bin_vals[0]) if bin_vals else 0,
                    "n": len(bin_vals)
                }
            }
            return score, detail

        elif self.rhs_type == "mixed":
            if not schema:
                raise ValueError("schema is required for rhs_type='mixed'.")

            blocks_detail = []
            weighted_sum, weight_total = 0.0, 0.0

            for bi, block in enumerate(schema):
                btype = block["type"]
                idxs  = block["indices"]
                w     = float(block.get("weight", 1.0))

                block_vals = []
                for row in rhs_values:
                    vec = []
                    for i in idxs:
                        if i < len(row):
                            vec.append(row[i])
                    if len(vec) == len(idxs):
                        block_vals.append(vec)

                if not block_vals or w <= 0.0:
                    continue

                # Compute normalized block score and raw metrics
                bscore, braw = self._block_score_detail(
                    btype, block_vals, ref_var=ref_var, ref_disp=ref_disp
                )

                blocks_detail.append({
                    "block": f"{btype}[{','.join(map(str, idxs))}]",
                    "weight": w,
                    "score": bscore,    # normalized [0,1]
                    "raw": braw         # original metrics per block-type
                })
                weighted_sum += w * bscore
                weight_total += w

            overall = (weighted_sum / weight_total) if weight_total > 0 else 0.0
            if not return_detail:
                return overall

            detail = {
                "type": "mixed",
                "score": overall,
                "blocks": blocks_detail,
                "weights_sum": weight_total
            }
            return overall, detail

        else:
            raise ValueError(f"Unsupported rhs_type: {self.rhs_type}")

    # ---------- Mixed-mode helpers with details ----------

    def _block_score_detail(
        self,
        btype: str,
        block_vals: List[List[Union[str, float, int]]],
        *,
        ref_var: Optional[float] = None,
        ref_disp: Optional[float] = None
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Returns (normalized_score_in_[0,1], raw_metrics_dict) for a block.
        Conventions:
            - Categorical: normalized entropy = 1 - H/log(K)
            - Continuous (1D): score = 1 / (1 + Var / scale)
            - Continuous (multi-d): score = 1 / (1 + Disp / scale) where Disp=mean dist to centroid
            - Multilabel: avg Jaccard ∈ [0,1]
        """
        if btype == "categorical":
            labels = [row[0] for row in block_vals]
            H = self._entropy(labels)
            K = max(1, len(set(labels)))
            denom = math.log(K + 1e-12)
            norm = 1.0 - (H / denom if denom > 0 else 0.0)
            raw = {
                "entropy": H,
                "purity": self._purity(labels),
                "gini": self._gini(labels),
                "counts": self._counts(labels),
                "K": K,
                "n": len(labels)
            }
            return norm, raw

        elif btype == "continuous":
            dim = len(block_vals[0])
            if dim == 1:
                vals = [float(v[0]) for v in block_vals]
                var = self._variance_1d(vals)
                scale = ref_var if (ref_var and ref_var > 0) else (self._safe_ref_from_range(vals) ** 2 or 1.0)
                score = 1.0 / (1.0 + (var / scale))
                raw = {
                    "variance": var,
                    "mean": sum(vals) / len(vals),
                    "mad": self._mad(vals),
                    "scale_var": scale,
                    "n": len(vals)
                }
                return score, raw
            else:
                vecs = [[float(x) for x in v] for v in block_vals]
                disp = self._mean_distance_nd(vecs)
                scale = ref_disp if (ref_disp and ref_disp > 0) else (self._safe_ref_from_range_nd(vecs) or 1.0)
                score = 1.0 / (1.0 + (disp / scale))
                raw = {
                    "dispersion_mean_dist": disp,
                    "centroid": self._centroid_nd(vecs),
                    "scale_disp": scale,
                    "dim": dim,
                    "n": len(vecs)
                }
                return score, raw

        elif btype == "multilabel":
            bin_vals = [[int(x != 0) for x in v] for v in block_vals]
            jac = self._avg_jaccard(bin_vals)
            raw = {
                "avg_jaccard": jac,
                "pairs": max(0, len(bin_vals) * (len(bin_vals) - 1) // 2),
                "dim": len(bin_vals[0]) if bin_vals else 0,
                "n": len(bin_vals)
            }
            return jac, raw

        else:
            raise ValueError(f"Unsupported block type in mixed schema: {btype}")

    # ---------- Utilities / base metrics ----------

    @staticmethod
    def _entropy(values: Sequence[Union[str, int]]) -> float:
        if not values:
            return 0.0
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        n = float(len(values))
        return -sum((c / n) * math.log((c / n) + 1e-12) for c in counts.values())

    @staticmethod
    def _gini(values: Sequence[Union[str, int]]) -> float:
        if not values:
            return 0.0
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        n = float(len(values))
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    @staticmethod
    def _purity(values: Sequence[Union[str, int]]) -> float:
        if not values:
            return 0.0
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        n = float(len(values))
        return max(c / n for c in counts.values())

    @staticmethod
    def _counts(values: Sequence[Union[str, int]]) -> Dict[Union[str, int], int]:
        counts: Dict[Union[str, int], int] = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        return counts

    @staticmethod
    def _variance_1d(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        n = float(len(values))
        m = sum(values) / n
        return sum((x - m) ** 2 for x in values) / n

    @staticmethod
    def _mad(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        n = float(len(values))
        m = sum(values) / n
        return sum(abs(x - m) for x in values) / n

    @staticmethod
    def _avg_jaccard(samples: List[List[int]]) -> float:
        n = len(samples)
        if n < 2:
            return 0.0
        sim_sum, pairs = 0.0, 0
        for i in range(n):
            a = samples[i]
            for j in range(i + 1, n):
                b = samples[j]
                L = min(len(a), len(b))
                inter = 0
                union = 0
                for k in range(L):
                    a1 = 1 if a[k] else 0
                    b1 = 1 if b[k] else 0
                    if a1 == 1 and b1 == 1:
                        inter += 1
                    if a1 == 1 or b1 == 1:
                        union += 1
                if union > 0:
                    sim_sum += inter / union
                    pairs += 1
        return sim_sum / pairs if pairs else 0.0

    @staticmethod
    def _mean_distance_nd(samples: List[List[float]]) -> float:
        if not samples:
            return 0.0
        n = float(len(samples))
        d = len(samples[0])
        centroid = [0.0] * d
        for x in samples:
            for i in range(d):
                centroid[i] += float(x[i])
        centroid = [c / n for c in centroid]
        total = 0.0
        for x in samples:
            total += math.sqrt(sum((float(x[i]) - centroid[i]) ** 2 for i in range(d)))
        return total / n

    @staticmethod
    def _centroid_nd(samples: List[List[float]]) -> List[float]:
        if not samples:
            return []
        n = float(len(samples))
        d = len(samples[0])
        centroid = [0.0] * d
        for x in samples:
            for i in range(d):
                centroid[i] += float(x[i])
        return [c / n for c in centroid]

    @staticmethod
    def _safe_ref_from_range(values: Sequence[float]) -> float:
        """Heuristic scale: (max-min)/4 fallback to 1.0 if degenerate."""
        if not values:
            return 1.0
        mx, mn = max(values), min(values)
        span = float(mx - mn)
        return (span / 4.0) if span > 1e-12 else 1.0

    @staticmethod
    def _safe_ref_from_range_nd(samples: List[List[Union[float, int]]]) -> float:
        """
        Heuristic scale for multi-dispersion:
        average (per-dim span)/4 aggregated as an L2 norm of spans.
        """
        if not samples:
            return 1.0
        d = len(samples[0])
        spans = []
        for j in range(d):
            col = [float(x[j]) for x in samples]
            spans.append((max(col) - min(col)) / 4.0 if (max(col) - min(col)) > 1e-12 else 1.0)
        return math.sqrt(sum(s * s for s in spans)) / max(1, d)

    @staticmethod
    def _empty_detail() -> Dict[str, Any]:
        return {"type": "empty", "score": 0.0}


if __name__ == "__main__":
    print("=== Static RHSClusterScorer Demo (with details) ===")

    # 1) Categorical (detail)
    cat_values = [["A"], ["A"], ["B"], ["A"], ["A"], ["B"]]
    cat_scorer = RHSClusterScorer(rhs_type="categorical")
    s, d = cat_scorer.quality(cat_values, return_detail=True)
    print("\nCategorical score:", s)
    print("Categorical detail:", d)

    # 2) Continuous (detail)
    cont_values = [[1.0], [1.2], [0.9], [1.05], [0.95], [1.1]]
    cont_scorer = RHSClusterScorer(rhs_type="continuous")
    s, d = cont_scorer.quality(cont_values, return_detail=True)
    print("\nContinuous score:", s)
    print("Continuous detail:", d)

    # 3) Multilabel (detail)
    multi_values = [[1,0,1], [1,1,0], [0,1,1], [1,1,1], [1,0,0]]
    multi_scorer = RHSClusterScorer(rhs_type="multilabel")
    s, d = multi_scorer.quality(multi_values, return_detail=True)
    print("\nMultilabel score:", s)
    print("Multilabel detail:", d)

    # 4) Mixed (detail)
    mixed_values = [
        ["A", 1.0, 1.1, 1,0,1],
        ["A", 0.9, 1.2, 1,1,0],
        ["A", 1.1, 1.0, 0,1,1],
        ["B", 1.0, 0.95,1,1,1],
        ["A", 0.95,1.05,1,0,0],
        ["A", 1.02,0.98,1,1,0],
    ]
    mixed_schema = [
        {"type":"categorical", "indices":[0],     "weight":1.0},
        {"type":"continuous",  "indices":[1,2],   "weight":1.0},
        {"type":"multilabel",  "indices":[3,4,5], "weight":1.0},
    ]
    mixed_scorer = RHSClusterScorer(rhs_type="mixed")
    s, d = mixed_scorer.quality(mixed_values, schema=mixed_schema, return_detail=True)
    print("\nMixed overall score:", s)
    print("Mixed detail:", d)