# Mechanism ablation (6 scenes x 20 seeds)

Delta_g fixed to the value selected by IZGC-Full per scene; BF / HD95 under the shared alpha-shape polygonisation.

| variant | ARI | BF | IoU_pen | HD95 (%diag) | BF (native contours) | median time (s) |
|---|---|---|---|---|---|---|
| IZGC-Full | 0.921±0.249 | 0.888±0.077 | 0.807±0.135 | 2.388±2.787 | 0.734 | 0.71 |
| IZGC-NoZP | 0.000±0.000 | 0.716±0.049 | 0.534±0.032 | 9.218±4.510 | 0.631 | 0.08 |
| IZGC-Uniform | 0.921±0.249 | 0.888±0.077 | 0.807±0.135 | 2.388±2.787 | 0.734 | 0.71 |
| Occ-CC | 0.769±0.420 | 0.858±0.106 | 0.757±0.159 | 3.929±4.651 | 0.858 | 0.23 |
| Occ-CC-fixed | 0.686±0.199 | 0.638±0.205 | 0.525±0.294 | 6.527±4.452 | 0.638 | 0.26 |

## Per scene

| scene | Full ARI / BF | Unif ARI / BF | OccCC ARI / BF | OccCC* ARI / BF | NoZP ARI / BF |
|---|---|---|---|---|---|
| density_3 | 0.999 / 0.945 | 0.999 / 0.945 | 1.000 / 0.949 | 0.556 / 0.448 | 0.000 / 0.756 |
| density_8 | 0.993 / 0.890 | 0.993 / 0.890 | 1.000 / 0.904 | 0.649 / 0.373 | 0.000 / 0.736 |
| gap_2 | 0.850 / 0.913 | 0.850 / 0.913 | 0.600 / 0.857 | 0.886 / 0.862 | 0.000 / 0.725 |
| gap_4 | 1.000 / 0.945 | 1.000 / 0.945 | 0.900 / 0.922 | 0.872 / 0.860 | 0.000 / 0.728 |
| nonconvex_c | 0.979 / 0.840 | 0.979 / 0.840 | 0.694 / 0.781 | 0.412 / 0.548 | 0.000 / 0.678 |
| nonconvex_u | 0.708 / 0.798 | 0.708 / 0.798 | 0.419 / 0.738 | 0.742 / 0.738 | 0.000 / 0.674 |

## Paired comparisons against IZGC-Full

Exact Wilcoxon signed-rank over the 120 scene-seed blocks; ties (identical output) are dropped by the signed-rank test and counted separately. Holm correction within each metric.

| metric | contrast | Full better | variant better | tie | median diff (non-zero) | W | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|---|
| ARI | Full vs IZGC-Uniform | 0 | 0 | 120 | +0.0000 | — | 1 | identical |
| ARI | Full vs Occ-CC | 30 | 17 | 73 | +0.0125 | 279 | 0.00512 | Full |
| ARI | Full vs IZGC-NoZP | 112 | 4 | 4 | +1.0000 | 10 | 8.54e-22 | Full |
| BF | Full vs IZGC-Uniform | 0 | 0 | 120 | +0.0000 | — | 1 | identical |
| BF | Full vs Occ-CC | 34 | 13 | 73 | +0.0514 | 199 | 0.000109 | Full |
| BF | Full vs IZGC-NoZP | 115 | 1 | 4 | +0.1800 | 1 | 2.77e-20 | Full |
| IoU_pen | Full vs IZGC-Uniform | 0 | 0 | 120 | +0.0000 | — | 1 | identical |
| IoU_pen | Full vs Occ-CC | 33 | 13 | 74 | +0.0136 | 230 | 0.00139 | Full |
| IoU_pen | Full vs IZGC-NoZP | 112 | 4 | 4 | +0.2695 | 14 | 3.85e-20 | Full |
| HD95 | Full vs IZGC-Uniform | 0 | 0 | 120 | +0.0000 | — | 1 | identical |
| HD95 | Full vs Occ-CC | 35 | 12 | 73 | -1.1132 | 181 | 4.01e-05 | Full |
| HD95 | Full vs IZGC-NoZP | 115 | 1 | 4 | -5.2435 | 6 | 3.15e-20 | Full |
