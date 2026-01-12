# PatternGridMapper

## LHS ↔ RHS 增量聚类映射与边界协同优化系统

---

## 0. 一句话目标（One-Sentence Goal）

从 **LHS 特征空间** 出发，自动构建多层级格子结构，在每个局部区域内对  **RHS 分布进行聚类建模** ，并通过  **增量扩展 + 质量判别 + 边界回溯 + 协同优化** ，挖掘出  **稳定、可解释、可泛化的 LHS→RHS 映射模式（区域化规则）** 。

---

## 1. 项目背景与问题动机

在很多真实数据场景中：

* 同一个全局模型难以解释 **局部规律**
* 不同特征区间内，RHS 的分布形态可能完全不同（单峰 / 多峰 / 噪声）
* 直接聚类 RHS 会忽略 **LHS 空间结构**
* 直接切分 LHS 又无法保证 RHS 的稳定性

本项目的核心思想是：

> **以 LHS 的空间结构为骨架，以 RHS 的分布一致性为约束，逐步发现“在哪些 LHS 区域内，RHS 呈现稳定且有意义的结构”。**

这不是一个黑盒预测模型，而是一个  **可解释的模式发现与规则构建系统** 。

---

## 2. 核心思想概览（High-Level Design）

整体流程可以概括为一句话：

> **先切 LHS，再验 RHS；先局部建模，再小步扩展；先找边界，再协同微调。**

系统强调以下原则：

* **结构优先** ：先构建 LHS 的空间结构（格子 / 区间）
* **局部建模** ：每个格子内部独立建模 RHS
* **增量评估** ：扩展时只评估新增样本，避免全量重算
* **边界可解释** ：明确“从哪里开始不再稳定”
* **结果可复用** ：最终产出结构化 grid packs，而非一次性模型

---

## 3. 核心算法流程（LHS ↔ RHS 增量映射）

### Step 1：LHS 递归划分（格子树构建）

* 基于多维 LHS 特征，采用递归切分思想（KD-Tree / Quadtree）
* 构建多层级、多粒度的 LHS 格子（grid / cell）
* 为每个格子记录样本数，并设置最小样本阈值

 **目标** ：得到一个覆盖整个 LHS 空间的结构化格子骨架。

---

### Step 2：一致性筛选（基础格子选择）

* 对每个叶子格子内的 RHS 分布进行一致性评估：
  * 类别熵 / 主导类占比
  * 方差 / 峰形 / 离散度
* 过滤掉 RHS 分布过于混乱或样本不足的格子
* 保留满足稳定性阈值的格子作为 **基础格子（Base Cells）**

 **目标** ：只在“值得建模”的 LHS 区域上继续深入。

---

### Step 3：RHS 初始聚类建模

* 在每个基础格子内部，对 RHS 进行轻量聚类建模：
  * GMM / HDBSCAN / MeanShift
  * 1D RHS 可使用 KDE / 峰数分析
* 记录聚类结构与质量指标：
  * 簇数 k
  * 中心 / 协方差
  * 轮廓系数、BIC / AIC
  * 类间最小距离（如马氏距离）

 **目标** ：得到每个 LHS 局部区域内的 RHS 结构描述。

---

### Step 4：LHS 扩展与增量评估（小步推进）

* 从基础格子出发，沿一个或多个 LHS 维度进行 **小步扩展**
* 只对 **新增样本** 做评估：
  * 是否能被已有 RHS 簇吸纳
  * 最近中心 / 责任度 / 密度适配性
* 计算关键指标：
  * 已知簇吸纳率 α
  * 未适配比例 1 − α
  * 高不确定比例 β
  * 全局质量变化（ΔSilhouette、ΔBIC、Δ类间距）

 **原则** ：

仅在“差异显著”时触发  **局部结构更新** ，避免全量重聚类。

---

### Step 5：边界判定（回溯最佳扩展步）

* 记录扩展过程中的事件序列：
  * reinforce / shift / split / merge / new / noise
* 在历史窗口中回溯：
  * 单峰 → 多峰
  * 质量显著下降 / 提升
* 将结构发生显著变化的那一步判定为 **最佳 LHS 边界**
* 同时标记 **高不确定区间（边界带）**

 **目标** ：明确“稳定模式的有效作用范围”。

---

### Step 6：基于 RHS 的 LHS 边界协同优化（局部打磨）

* 在候选边界附近构建 **窄边带**
* 沿各 LHS 维度进行坐标下降式微调：
  1. 在当前区间内，对 RHS 快速重对齐

     （K-means / 加权 K-means / Gravity K-means）
  2. 计算目标函数：

J=Purity+α⋅Silhouette−β⋅Leakage−γ⋅ComplexityJ = \text{Purity}

+ \alpha \cdot \text{Silhouette}

- \beta \cdot \text{Leakage}
- \gamma \cdot \text{Complexity}**J**=**Purity**+**α**⋅**Silhouette**−**β**⋅**Leakage**−**γ**⋅**Complexity**

3. 若 J 提升则接受边界移动，否则回退

* 多维循环，直至收敛或达到迭代上限

 **产出** ：

* 精炼后的 LHS 边界
* 更新后的 RHS 聚类参数

---

## 4. 项目目录结构说明

<pre class="overflow-visible! px-0!" data-start="2410" data-end="3185"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-text"><span><span>PatternGridMapper/
├─ backend/
│  └─ src/
│     ├─ data/
│     │  ├─ raw/                  # 原始数据（示例：wine_quality）
│     │  └─ processed/            # 预处理后的数据 + 元信息
│     ├─ preprocessors/           # 数据预处理逻辑
│     ├─ grid_partition/          # LHS 格子 / 区间构建
│     ├─ evaluation/              # RHS 聚类质量评估与判定
│     ├─ region_expansion/        # LHS 区域增量扩展
│     ├─ grid_pipeline/           # 端到端聚类与边界流水线
│     ├─ data_io/                 # 文件读写工具
│     └─ output/
│        └─ grid_packs/            # 最终结构化模式产物
│           ├─ cells/              # 每个格子的 RHS 聚类结果
│           ├─ flat_index.jsonl    # 扁平索引（便于检索）
│           └─ packs_summary.json  # 全局汇总
├─ tests/
├─ frontend/                      # 可视化 / 交互（预留）
├─ README_en.md
├─ README_cn.md
└─ requirements.txt
</span></span></code></div></div></pre>

---

## 5. 输出结果（Grid Packs）

本项目的最终产物不是模型权重，而是：

* **Grid Packs** ：一组结构化的 LHS→RHS 区域模式
* 每个 cell 包含：
  * LHS 区间定义
  * RHS 聚类结构
  * 质量指标
  * 边界与不确定性信息
* 支持：
  * 规则解释
  * 模式检索
  * 迁移分析
  * 后续 embedding / Graph / LLM 归纳

---

## 6. 适用场景

* 可解释模式发现（Pattern Mining）
* 区域化规则抽取（Rule Discovery）
* 复杂分布下的局部建模
* 特征空间分段分析
* 结构化知识构建（Tree + Grid + Graph）

---

## 7. 项目定位总结

> **PatternGridMapper 是一个以 LHS 空间结构为骨架、以 RHS 分布稳定性为约束，通过增量扩展与边界协同优化，自动发现可解释区域化模式的结构化规则挖掘系统。**
