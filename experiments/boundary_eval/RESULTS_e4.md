# E4 — 强基线：HDBSCAN 与障碍感知 OD-DBSCAN

现有六个基线保留不动。新增两个，只进入"主要对比"实验，不铺到全部表格：

| 新增 | 进入的实验 | 目的 |
|---|---|---|
| HDBSCAN | 边界协议（表 4）、六城市真实数据（表 6/7）、屏障实验（表 9） | 异质密度与任意形状的标准强基线；检验"区域划分是否真的需要场重构" |
| OD-DBSCAN | 仅屏障实验（表 9） | 可复现的障碍感知基线；检验"约束能力是否只有零点注入能提供" |

AUTOCLUST+ 未采用：无参考实现、三个全局阈值需按数据集人工读直方图、输出是三角网划分而非点划分。纳入等于往表里放第二个"手工调过"的方法。OD-DBSCAN 用 DBSCAN 自己的两个参数，在同一套五验证种子上扫描。

## 1. 方法定义

- **HDBSCAN**：`sklearn.cluster.HDBSCAN`，`cluster_selection_epsilon = 0`，`allow_single_cluster = False`。只调 `min_cluster_size ∈ {2,4,…,100}`、`min_samples ∈ {1,3,…,19}`（边界场景）；城市数据 `mcs ∈ {5,…,100 step 5}`、`ms ∈ {1,3,5,10,20,50}`。低密度点记为 −1。
- **OD-DBSCAN**：把欧氏距离换成"不穿越障碍的最短路"。在 1 单位栅格上建 8 邻接图（禁止切角），障碍带内的格点不可通行；落在带内的观测点用 `distance_transform_edt` 吸附到最近可通行格（否则每个带内点都会在墙上打一个洞——直线族约 1/6 的点落在带内）。`scipy.sparse.csgraph.dijkstra` 多源求解，得到 640×640 的避障距离矩阵，再用 `DBSCAN(metric='precomputed')`。参数 `eps ∈ {1..20}`、`min_samples ∈ {2,8,…,46}`。

## 2. 边界协议（6 场景 × 20 种子 = 120 块）

| 方法 | BF_α | IoU_pen | ARI | HD95_α (%diag) |
|---|---|---|---|---|
| IZGC-Full | 0.888±0.077 | 0.807±0.135 | 0.921±0.249 | 2.39±2.79 |
| **HDBSCAN** | **0.893±0.066** | **0.829±0.112** | **0.985±0.050** | **1.69±1.00** |

配对 Wilcoxon（120 块）：

| 指标 | IZGC 更好 | HDBSCAN 更好 | 平 | 中位差 | p |
|---|---|---|---|---|---|
| ARI | 13 | 37 | 70 | −0.012 | 4.2e−5 |
| BF_α | 62 | 56 | 2 | +0.002 | 0.89 |
| IoU_pen | 16 | 31 | 73 | −0.014 | 6.4e−5 |
| HD95_α | 61 | 59 | 0 | −0.008 | 0.024 |

结论：**边界 F1 与 IZGC 不可分**（0.893 vs 0.888，p=0.89），但 HDBSCAN 的点划分更强（ARI 0.985 vs 0.921），差距集中在 `nonconvex_u`（0.945 vs 0.708）与 `gap_2`（0.970 vs 0.850）。它是点标签 + 事后 alpha-shape，不返回闭合区域。

## 3. 屏障实验（4 族 × 20 种子 = 80 块，r_b=0.1）

| 方法 | Linear | Curvilinear | Areal | Passage | BOR | ARI | BF_α | 噪声 |
|---|---|---|---|---|---|---|---|---|
| HDBSCAN | 41.3 | 33.8 | 12.2 | 41.3 | 39.2 | 0.242 | 0.527 | 14.5 |
| **OD-DBSCAN** | **3.9** | **2.0** | **0.0** | **27.9** | 35.3 | **0.772** | **0.848** | 3.8 |
| IZGC + barrier | 4.5 | 6.1 | 0.5 | 37.7 | **16.8** | 0.730 | 0.649 | 0.0 |

OD-DBSCAN vs IZGC+barrier（80 块）：CVR OD 胜 60 平 5（中位差 0.9 个百分点，p=2.9e−7）；ARI 0.772 vs 0.730（OD 胜 56，p=9.6e−6）；BF 0.848 vs 0.649（OD 胜 73，p=3.7e−13）；BOR IZGC 胜 60 平 20（16.8 vs 35.3，p=1.6e−11）。
OD-DBSCAN vs 每个盲基线：CVR 全部 p ≤ 5.6e−13。

解释：OD-DBSCAN 输出点标签，区域由 alpha-shape 事后勾勒，两岩相距仅数单位，形状会在岸边合拢，故 BOR 翻倍；IZGC 的边界是"水体处场为零"的等值线，区域止于岸线。代价是等值线跟随观测密度而非外轮廓，统一多边形化后 BF 降到 0.649。

Passage 族两者都失效（37.7 / 27.9）：开口可通行时，岸间避障距离从 79.4 降到 31.5，任何遵循可达性的方法都会重连。

## 4. 六城市真实数据（CS / DBI）

| 城市 | IZGC | HDBSCAN | 备注 |
|---|---|---|---|
| 长沙 | 0.5567 / 0.3562 | 0.5642 / 0.3359 | HDBSCAN 略高 |
| 湘潭 | 0.7694 / 0.2866 | 0.7549 / **0.2028** | DBI 最优换成 HDBSCAN |
| 株洲 | 0.8417 / 0.1504 | 0.8363 / 0.1678 | |
| 益阳 | **0.8533 / 0.1436** | 0.8500 / 0.1524 | |
| 衡阳 | 0.5669 / 0.3565 | 0.5669 / 0.3574 | 持平 |
| 常德 | **0.8364 / 0.1496** | 0.2394 / 0.4855 | HDBSCAN 分成 6 片，CS 崩 |

八算法平均秩：CS 为 IZGC 2.42、CLIQUE 2.42、DBSCAN 2.67、HDBSCAN 5.33、GMM 5.50、K-means++ 5.50、BANG 5.75、DPC-FWSN 6.42；DBI 为 DBSCAN 2.75、IZGC 2.83、CLIQUE 3.00、BANG 3.42、HDBSCAN 4.42、DPC-FWSN 6.08、K-means++ 6.75、GMM 6.75。

## 5. 复现

```bash
# 边界（6 场景 × 20 种子）
py -3.11 run_boundary.py --methods HDBSCAN --seeds 20 --out results_boundary_e4.csv

# 屏障（4 族 × 20 种子）
py -3.11 barrier_experiment.py --stage tune --methods HDBSCAN OD-DBSCAN --workers 8
py -3.11 barrier_experiment.py --stage main --methods HDBSCAN OD-DBSCAN --seeds 20 \
        --out results_barrier_e4.csv

# 城市（6 城）
py -3.11 ../../GeoInformatica/06_experiments/run_hdbscan_utm.py
```
