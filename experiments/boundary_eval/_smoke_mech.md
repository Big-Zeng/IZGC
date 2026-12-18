# Mechanism ablation (6 scenes x 20 seeds)

Delta_g fixed to the value selected by IZGC-Full per scene; BF / HD95 under the shared alpha-shape polygonisation.

| variant | ARI | BF | IoU_pen | HD95 (%diag) | BF (native contours) | median time (s) |
|---|---|---|---|---|---|---|
| IZGC-Full | 1.000±nan | 0.933±nan | 0.936±nan | 1.302±nan | 0.853 | 0.32 |
| IZGC-NoZP | 0.000±nan | 0.704±nan | 0.469±nan | 5.926±nan | 0.610 | 0.08 |
| IZGC-Uniform | 1.000±nan | 0.933±nan | 0.936±nan | 1.302±nan | 0.853 | 0.67 |
| Occ-CC | 0.857±nan | 0.808±nan | 0.802±nan | 2.409±nan | 0.808 | 0.21 |

## Per scene

| scene | Full ARI / BF | Unif ARI / BF | OccCC ARI / BF | NoZP ARI / BF |
|---|---|---|---|---|
| gap_4 | 1.000 / 0.933 | 1.000 / 0.933 | 0.857 / 0.808 | 0.000 / 0.704 |

## Paired Wilcoxon (IZGC-Full vs variant, Holm over 2 contrasts)

| metric | contrast | median diff | W | p (Holm) | winner |
|---|---|---|---|---|---|
