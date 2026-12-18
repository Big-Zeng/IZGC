# Mechanism ablation (6 scenes x 20 seeds)

Delta_g fixed to the value selected by IZGC-Full per scene; BF / HD95 under the shared alpha-shape polygonisation.

| variant | ARI | BF | IoU_pen | HD95 (%diag) | BF (native contours) | median time (s) |
|---|---|---|---|---|---|---|
| IZGC-Full | 0.990±0.018 | 0.892±0.063 | 0.828±0.109 | 1.728±0.882 | 0.704 | 0.68 |
| IZGC-NoZP | 0.000±0.000 | 0.692±0.027 | 0.522±0.026 | 9.374±4.583 | 0.632 | 0.10 |
| IZGC-Uniform | 0.990±0.018 | 0.892±0.063 | 0.828±0.109 | 1.728±0.882 | 0.704 | 0.72 |
| Occ-CC | 0.888±0.297 | 0.872±0.102 | 0.789±0.152 | 2.893±4.034 | 0.872 | 0.25 |
| Occ-CC-fixed | 0.733±0.171 | 0.647±0.204 | 0.573±0.285 | 6.559±4.957 | 0.647 | 0.30 |

## Per scene

| scene | Full ARI / BF | Unif ARI / BF | OccCC ARI / BF | OccCC* ARI / BF | NoZP ARI / BF |
|---|---|---|---|---|---|
| density_3 | 1.000 / 0.919 | 1.000 / 0.919 | 1.000 / 0.919 | 0.578 / 0.415 | 0.000 / 0.722 |
| density_8 | 1.000 / 0.894 | 1.000 / 0.894 | 1.000 / 0.894 | 0.663 / 0.398 | 0.000 / 0.695 |
| gap_2 | 1.000 / 0.953 | 1.000 / 0.953 | 1.000 / 0.953 | 0.907 / 0.849 | 0.000 / 0.702 |
| gap_4 | 1.000 / 0.953 | 1.000 / 0.953 | 1.000 / 0.953 | 0.907 / 0.849 | 0.000 / 0.707 |
| nonconvex_c | 0.982 / 0.804 | 0.982 / 0.804 | 0.491 / 0.719 | 0.537 / 0.590 | 0.000 / 0.665 |
| nonconvex_u | 0.959 / 0.828 | 0.959 / 0.828 | 0.834 / 0.793 | 0.806 / 0.781 | 0.000 / 0.663 |

## Paired Wilcoxon (IZGC-Full vs variant, Holm over 2 contrasts)

| metric | contrast | median diff | W | p (Holm) | winner |
|---|---|---|---|---|---|
| ARI | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| ARI | Full vs Occ-CC | +0.0000 | 2 | 0.75 | Occ-CC |
| ARI | Full vs IZGC-NoZP | +1.0000 | 0 | 0.00146 | Full |
| BF | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| BF | Full vs Occ-CC | +0.0000 | 1 | 0.5 | Occ-CC |
| BF | Full vs IZGC-NoZP | +0.1973 | 0 | 0.00146 | Full |
| IoU_pen | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| IoU_pen | Full vs Occ-CC | +0.0000 | 2 | 0.75 | Occ-CC |
| IoU_pen | Full vs IZGC-NoZP | +0.2773 | 0 | 0.00146 | Full |
| HD95 | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| HD95 | Full vs Occ-CC | +0.0000 | 0 | 0.25 | Occ-CC |
| HD95 | Full vs IZGC-NoZP | -5.6010 | 0 | 0.00146 | Full |
