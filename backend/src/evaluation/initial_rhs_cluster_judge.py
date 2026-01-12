import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import math
from typing import List, Union, Dict, Any, Optional, Tuple


class InitialRHSClusterJudge:
    """
    Judge whether a set of RHS values (from one LHS cell) already looks like a 
    single-cluster seed (k=1 initial cluster).

    Robustness highlights:
        - Categorical: rare-category folding + score = max(purity, 1 - H/logK)
        - Continuous: three compactness scores (range-based, CV-based with robust scale,
          MAD-based variance) and take the maximum
        - Multilabel: Jaccard with stride sampling and epsilon smoothing
        - Mixed: block-wise normalized scores with optional adaptive weighting

    Public API:
        judge(rhs_values, rhs_type, schema=None) -> {
            "pass": bool, "score": float in [0,1], "reason": str, "n": int, "detail": dict
        }
    """

    def __init__(
        self,
        *,
        pass_threshold: float = 0.7,
        borderline_low: float = 0.6,
        n_min: int = 10,
        split_gain_threshold: float = 0.15,
        # Robustness knobs
        min_cat_frac: float = 0.02,        # fold categories with <2% freq into OTHER for entropy only
        tau_cv: float = 0.05,              # CV scale: std / (tau * max(|mean|, robust_scale))
        max_pairs_for_jaccard: int = 300,  # cap pair count for multilabel Jaccard
        jaccard_eps: float = 1e-6,         # smoothing for union=0 cases
        adaptive_block_weight: bool = False  # mixed-mode: adapt weight by sqrt(n_block)
    ):
        self.pass_threshold = pass_threshold
        self.borderline_low = borderline_low
        self.n_min = n_min
        self.split_gain_threshold = split_gain_threshold

        self.min_cat_frac = min_cat_frac
        self.tau_cv = tau_cv
        self.max_pairs_for_jaccard = max_pairs_for_jaccard
        self.jaccard_eps = jaccard_eps
        self.adaptive_block_weight = adaptive_block_weight

    # ---------- Public API ----------
    def judge(
        self,
        rhs_values: List[List[Union[str, float, int]]],
        rhs_type: str,
        schema: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        n = len(rhs_values or [])
        if n == 0:
            return {"pass": False, "score": 0.0, "reason": "empty", "n": 0, "detail": {}}
        if n < self.n_min:
            return {"pass": False, "score": 0.0, "reason": f"n<{self.n_min}", "n": n, "detail": {}}

        score, detail = self._compactness_score_01(rhs_values, rhs_type, schema=schema)

        if score >= self.pass_threshold:
            return {"pass": True, "score": score, "reason": "compact_enough", "n": n, "detail": detail}
        if score < self.borderline_low:
            return {"pass": False, "score": score, "reason": "too_diffuse", "n": n, "detail": detail}

        # Borderline case: apply a light k=1 vs k=2 split gain on a 1D projection
        gain = self._split_gain_k2(rhs_values, rhs_type, schema=schema)
        detail["split_gain"] = gain
        if gain < self.split_gain_threshold:
            return {"pass": True, "score": score, "reason": "borderline_low_gain", "n": n, "detail": detail}
        else:
            return {"pass": False, "score": score, "reason": "borderline_high_gain", "n": n, "detail": detail}

    # ---------- Core compactness (normalized to [0,1]) ----------
    def _compactness_score_01(
        self,
        rhs_values: List[List[Union[str, float, int]]],
        rhs_type: str,
        schema: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[float, Dict[str, Any]]:
        if rhs_type == "categorical":
            labels = [row[0] for row in rhs_values]
            n = len(labels)
            # raw counts for purity
            counts_raw: Dict[Union[str, int], int] = {}
            for v in labels:
                counts_raw[v] = counts_raw.get(v, 0) + 1
            purity = max(c / n for c in counts_raw.values()) if n else 0.0
            # fold rare categories for entropy robustness (do not affect purity)
            rare_threshold = max(1, int(self.min_cat_frac * n))
            counts_folded: Dict[Union[str, int], int] = {}
            rare_sum = 0
            for k, c in counts_raw.items():
                if c < rare_threshold:
                    rare_sum += c
                else:
                    counts_folded[k] = c
            if rare_sum > 0:
                counts_folded["_OTHER_"] = counts_folded.get("_OTHER_", 0) + rare_sum
            K = max(1, len(counts_folded))
            H = -sum((c / n) * math.log((c / n) + 1e-12) for c in counts_folded.values())
            denom = math.log(K + 1e-12)
            score_entropy = 1.0 - (H / denom if denom > 0 else 0.0)
            score = max(purity, score_entropy)
            return score, {
                "type": "categorical",
                "raw": {
                    "entropy": H, "counts": counts_raw, "K": K, "n": n,
                    "purity": purity, "score_entropy": score_entropy,
                    "rare_threshold": rare_threshold
                }
            }

        elif rhs_type == "continuous":
            vals = [float(row[0]) for row in rhs_values]
            n = len(vals)
            m = sum(vals) / n
            var = sum((x - m) ** 2 for x in vals) / n
            std = math.sqrt(max(var, 0.0))

            # 1) range-based variance normalization
            scale_var = self._ref_var_from_range(vals)
            score_range = 1.0 / (1.0 + (var / (scale_var if scale_var > 0 else 1.0)))

            # 2) CV-based with robust denominator: max(|mean|, robust_scale)
            s_ref = max(self._mad(vals), self._iqr(vals) / 1.349, 1e-8)  # 1.349 ~ sigma-to-IQR
            denom_cv = self.tau_cv * max(abs(m), s_ref)
            score_cv = 1.0 / (1.0 + (std / denom_cv))

            # 3) robust variance via MAD
            sigma = max(self._mad(vals), 1e-8)
            var_rob = sigma * sigma
            score_rob = 1.0 / (1.0 + (var_rob / (scale_var if scale_var > 0 else 1.0)))

            score = max(score_range, score_cv, score_rob)
            return score, {
                "type": "continuous",
                "raw": {
                    "variance": var, "std": std, "mean": m, "n": n,
                    "scale_var": scale_var, "score_range": score_range,
                    "tau_cv": self.tau_cv, "s_ref": s_ref, "score_cv": score_cv,
                    "sigma_mad": sigma, "score_rob": score_rob
                }
            }

        elif rhs_type == "multilabel":
            bin_vals = [[1 if x else 0 for x in row] for row in rhs_values]
            n = len(bin_vals)
            d = len(bin_vals[0]) if n else 0
            # stride-sampled pairs to cap O(n^2)
            total_pairs = n * (n - 1) // 2
            step = 1
            if total_pairs > self.max_pairs_for_jaccard and self.max_pairs_for_jaccard > 0:
                step = max(1, total_pairs // self.max_pairs_for_jaccard)

            eps = self.jaccard_eps
            sim_sum, pairs = 0.0, 0
            for i in range(n):
                for j in range(i + 1, n, step):
                    a, b = bin_vals[i], bin_vals[j]
                    inter = 0
                    union = 0
                    for k in range(d):
                        if a[k] == 1 and b[k] == 1:
                            inter += 1
                        if a[k] == 1 or b[k] == 1:
                            union += 1
                    ratio = (inter + eps) / (union + eps)
                    sim_sum += ratio
                    pairs += 1
            jac = (sim_sum / pairs) if pairs else 0.0
            return jac, {"type": "multilabel", "raw": {"avg_jaccard": jac, "pairs": pairs, "dim": d, "n": n}}

        elif rhs_type == "mixed":
            if not schema:
                raise ValueError("schema required for mixed rhs_type")
            weighted, wsum, blocks = 0.0, 0.0, []
            for blk in schema:
                btype, idxs = blk["type"], blk["indices"]
                w = float(blk.get("weight", 1.0))
                # extract block values
                block_vals: List[List[Union[str, float, int]]] = []
                for row in rhs_values:
                    vec = [row[i] for i in idxs if i < len(row)]
                    if len(vec) == len(idxs):
                        block_vals.append(vec)
                if not block_vals or w <= 0:
                    continue

                sc, raw = self._block_score_01_light(btype, block_vals)
                n_blk = raw.get("n", len(block_vals))
                w_eff = w
                if self.adaptive_block_weight:
                    # mild adaptation by sqrt(n_block)
                    w_eff = w * math.sqrt(max(n_blk, 1.0))

                weighted += w_eff * sc
                wsum += w_eff
                blocks.append({
                    "block": f"{btype}[{','.join(map(str, idxs))}]",
                    "score": sc, "raw": raw, "weight": w, "weight_effective": w_eff
                })

            overall = (weighted / wsum) if wsum > 0 else 0.0
            return overall, {"type": "mixed", "blocks": blocks, "weights_sum": wsum}

        else:
            raise ValueError(f"Unsupported rhs_type {rhs_type}")

    # ---------- Helpers ----------
    @staticmethod
    def _ref_var_from_range(vals: List[float]) -> float:
        """Reference variance ~ (range/4)^2, fallback to 1.0 for degenerate spans."""
        if not vals:
            return 1.0
        span = max(vals) - min(vals)
        return (span / 4.0) ** 2 if span > 1e-12 else 1.0

    @staticmethod
    def _mad(vals: List[float]) -> float:
        """Robust scale via Median Absolute Deviation; returns sigma ≈ 1.4826*MAD."""
        n = len(vals)
        if n == 0:
            return 0.0
        xs = sorted(vals)
        med = xs[n // 2]
        devs = sorted(abs(x - med) for x in xs)
        mad = devs[len(devs) // 2]
        return 1.4826 * mad  # scale factor for normal-like data

    @staticmethod
    def _iqr(vals: List[float]) -> float:
        """Interquartile range (Q3 - Q1)."""
        if not vals:
            return 0.0
        xs = sorted(vals)
        def q(pct: float) -> float:
            # nearest-rank style quantile
            k = int(round((pct / 100.0) * (len(xs) - 1)))
            k = max(0, min(len(xs) - 1, k))
            return xs[k]
        return q(75.0) - q(25.0)

    def _block_score_01_light(
        self,
        btype: str,
        block_vals: List[List[Union[str, float, int]]]
    ) -> Tuple[float, Dict[str, Any]]:
        """Normalized block score with robust rules; used in mixed-mode."""
        if btype == "categorical":
            labels = [row[0] for row in block_vals]
            n = len(labels)
            counts_raw: Dict[Union[str, int], int] = {}
            for v in labels:
                counts_raw[v] = counts_raw.get(v, 0) + 1
            purity = max(c / n for c in counts_raw.values()) if n else 0.0
            # fold rare categories for entropy robustness
            rare_threshold = max(1, int(0.02 * n))
            counts_folded: Dict[Union[str, int], int] = {}
            rare_sum = 0
            for k, c in counts_raw.items():
                if c < rare_threshold:
                    rare_sum += c
                else:
                    counts_folded[k] = c
            if rare_sum > 0:
                counts_folded["_OTHER_"] = counts_folded.get("_OTHER_", 0) + rare_sum
            K = max(1, len(counts_folded))
            H = -sum((c / n) * math.log((c / n) + 1e-12) for c in counts_folded.values())
            denom = math.log(K + 1e-12)
            score_entropy = 1.0 - (H / denom if denom > 0 else 0.0)
            score = max(purity, score_entropy)
            return score, {"entropy": H, "counts": counts_raw, "K": K, "n": n, "purity": purity}

        elif btype == "continuous":
            vals = [float(v[0]) for v in block_vals]
            n = len(vals)
            m = sum(vals) / n
            var = sum((x - m) ** 2 for x in vals) / n
            std = math.sqrt(max(var, 0.0))
            scale_var = self._ref_var_from_range(vals)
            score_range = 1.0 / (1.0 + (var / (scale_var if scale_var > 0 else 1.0)))
            s_ref = max(self._mad(vals), self._iqr(vals) / 1.349, 1e-8)
            denom_cv = self.tau_cv * max(abs(m), s_ref)
            score_cv = 1.0 / (1.0 + (std / denom_cv))
            sigma = max(self._mad(vals), 1e-8)
            var_rob = sigma * sigma
            score_rob = 1.0 / (1.0 + (var_rob / (scale_var if scale_var > 0 else 1.0)))
            score = max(score_range, score_cv, score_rob)
            return score, {
                "variance": var, "std": std, "mean": m, "n": n,
                "scale_var": scale_var, "score_range": score_range,
                "tau_cv": self.tau_cv, "s_ref": s_ref, "score_cv": score_cv,
                "sigma_mad": sigma, "score_rob": score_rob
            }

        elif btype == "multilabel":
            bin_vals = [[1 if x else 0 for x in row] for row in block_vals]
            n = len(bin_vals)
            d = len(bin_vals[0]) if n else 0
            total_pairs = n * (n - 1) // 2
            step = 1
            if total_pairs > self.max_pairs_for_jaccard and self.max_pairs_for_jaccard > 0:
                step = max(1, total_pairs // self.max_pairs_for_jaccard)
            eps = self.jaccard_eps
            sim_sum, pairs = 0.0, 0
            for i in range(n):
                for j in range(i + 1, n, step):
                    a, b = bin_vals[i], bin_vals[j]
                    inter = 0
                    union = 0
                    for k in range(d):
                        if a[k] and b[k]:
                            inter += 1
                        if a[k] or b[k]:
                            union += 1
                    ratio = (inter + eps) / (union + eps)
                    sim_sum += ratio
                    pairs += 1
            jac = (sim_sum / pairs) if pairs else 0.0
            return jac, {"avg_jaccard": jac, "pairs": pairs, "dim": d, "n": n}

        else:
            raise ValueError(f"Unsupported block type {btype}")

    def _split_gain_k2(
        self,
        rhs_values: List[List[Union[str, float, int]]],
        rhs_type: str,
        schema: Optional[List[Dict[str, Any]]] = None
    ) -> float:
        """
        Very lightweight k=1 vs k=2 split gain based on a 1D projection.
        This is only used for borderline decisions to avoid unnecessary expansions.
        """
        try:
            vec = self._to_1d_projection(rhs_values, rhs_type, schema)
            if len(vec) < 2:
                return 0.0
            m = sum(vec) / len(vec)
            sse1 = sum((x - m) ** 2 for x in vec)
            # initialize with min/max and run a few Lloyd steps
            c1, c2 = min(vec), max(vec)
            for _ in range(3):
                g1 = [x for x in vec if abs(x - c1) <= abs(x - c2)]
                g2 = [x for x in vec if abs(x - c2) < abs(x - c1)]
                if not g1 or not g2:
                    break
                c1 = sum(g1) / len(g1)
                c2 = sum(g2) / len(g2)
            sse2 = sum((x - (c1 if abs(x - c1) <= abs(x - c2) else c2)) ** 2 for x in vec)
            if sse1 <= 1e-12:
                return 0.0
            return max(0.0, min(1.0, (sse1 - sse2) / sse1))
        except Exception:
            return 0.0

    def _to_1d_projection(
        self,
        rhs_values: List[List[Union[str, float, int]]],
        rhs_type: str,
        schema: Optional[List[Dict[str, Any]]] = None
    ) -> List[float]:
        """Cheap 1D projection for split-gain fallback."""
        if rhs_type == "continuous":
            return [float(v[0]) for v in rhs_values]
        if rhs_type == "categorical":
            labels = [row[0] for row in rhs_values]
            major = max(set(labels), key=labels.count)
            return [1.0 if l == major else 0.0 for l in labels]
        if rhs_type == "multilabel":
            return [float(sum(1 if x else 0 for x in row)) for row in rhs_values]
        if rhs_type == "mixed":
            if schema:
                # prefer continuous blocks; fallback to categorical indicator
                for blk in schema:
                    if blk["type"] == "continuous":
                        vals: List[float] = []
                        for row in rhs_values:
                            vec = [row[i] for i in blk["indices"] if i < len(row)]
                            if len(vec) == len(blk["indices"]):
                                vals.append(sum(float(x) for x in vec) / len(vec))
                        if len(vals) >= 2:
                            return vals
            return self._to_1d_projection([[row[0]] for row in rhs_values], "categorical")
        return []


if __name__ == "__main__":
    print("=== InitialRHSClusterJudge robust demo ===")
    judge = InitialRHSClusterJudge(pass_threshold=0.7, borderline_low=0.6, n_min=5)

    # 1) Categorical: majority vs balanced
    cat_values_major = [["A"]]*8 + [["B"]]*2
    cat_values_bal = [["A"]]*5 + [["B"]]*5
    print("\n[Categorical-majority 8:2] result:", judge.judge(cat_values_major, rhs_type="categorical"))
    print("[Categorical-balanced 5:5] result:", judge.judge(cat_values_bal, rhs_type="categorical"))

    # 2) Continuous: tight vs spread
    cont_tight = [[1.00],[1.01],[0.99],[1.02],[0.98],[1.00],[1.01],[0.99],[1.02],[0.98]]
    cont_spread = [[0.5],[1.6],[1.2],[0.8],[1.9],[0.4],[1.5],[0.7],[1.8],[0.6]]
    print("\n[Continuous-tight] result:", judge.judge(cont_tight, rhs_type="continuous"))
    print("[Continuous-spread] result:", judge.judge(cont_spread, rhs_type="continuous"))

    # 3) Multilabel: high vs low Jaccard similarity
    multi_high = [[1,0,1]]*5 + [[1,1,1]]*5
    multi_low  = [[1,0,1],[0,1,0],[1,1,0],[0,0,1],[1,0,0],[0,1,1],[1,1,1],[0,0,0],[1,0,1],[0,1,0]]
    print("\n[Multilabel-high] result:", judge.judge(multi_high, rhs_type="multilabel"))
    print("[Multilabel-low]  result:", judge.judge(multi_low,  rhs_type="multilabel"))

    # 4) Mixed: categorical + 2D continuous + multilabel
    mixed_values = [
        ["A", 1.00, 1.02, 1,0,1],
        ["A", 1.01, 0.99, 1,1,1],
        ["A", 0.98, 1.00, 1,0,1],
        ["A", 1.02, 1.01, 1,1,1],
        ["A", 0.99, 0.98, 1,0,1],
        ["B", 1.00, 1.00, 1,1,1],  # outlier
        ["A", 1.01, 0.97, 1,0,1],
        ["A", 0.99, 1.03, 1,1,1],
        ["A", 1.02, 0.99, 1,0,1],
        ["A", 1.00, 1.01, 1,1,1],
    ]
    mixed_schema = [
        {"type":"categorical", "indices":[0],     "weight":1.0},
        {"type":"continuous",  "indices":[1,2],   "weight":1.0},
        {"type":"multilabel",  "indices":[3,4,5], "weight":1.0},
    ]
    print("\n[Mixed] result:", judge.judge(mixed_values, rhs_type="mixed", schema=mixed_schema))
