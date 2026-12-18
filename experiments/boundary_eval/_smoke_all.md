# Mechanism ablation (6 scenes x 20 seeds)

Delta_g fixed to the value selected by IZGC-Full per scene; BF / HD95 under the shared alpha-shape polygonisation.

| variant | ARI | BF | IoU_pen | HD95 (%diag) | BF (native contours) | median time (s) |
|---|---|---|---|---|---|---|
| IZGC-Full | 0.988±0.018 | 0.890±0.060 | 0.815±0.111 | 1.643±0.665 | 0.669 | 0.65 |
| IZGC-NoZP | 0.000±0.000 | 0.704±0.029 | 0.506±0.029 | 9.142±4.974 | 0.635 | 0.10 |
| IZGC-Uniform | 0.988±0.018 | 0.890±0.060 | 0.815±0.111 | 1.643±0.665 | 0.670 | 0.73 |
| Occ-CC | 0.724±0.187 | 0.627±0.206 | 0.552±0.285 | 6.920±5.156 | 0.627 | 0.29 |

## Per scene

| scene | Full ARI / BF | Unif ARI / BF | OccCC ARI / BF | NoZP ARI / BF |
|---|---|---|---|---|
| density_3 | 1.000 / 0.940 | 1.000 / 0.940 | 0.592 / 0.450 | 0.000 / 0.745 |
| density_8 | 1.000 / 0.903 | 1.000 / 0.903 | 0.646 / 0.352 | 0.000 / 0.718 |
| gap_2 | 1.000 / 0.933 | 1.000 / 0.933 | 0.857 / 0.808 | 0.000 / 0.712 |
| gap_4 | 1.000 / 0.933 | 1.000 / 0.933 | 0.857 / 0.808 | 0.000 / 0.704 |
| nonconvex_c | 0.963 / 0.812 | 0.963 / 0.812 | 0.457 / 0.539 | 0.000 / 0.677 |
| nonconvex_u | 0.966 / 0.816 | 0.966 / 0.816 | 0.934 / 0.806 | 0.000 / 0.666 |

## Paired Wilcoxon (IZGC-Full vs variant, Holm over 2 contrasts)

| metric | contrast | median diff | W | p (Holm) | winner |
|---|---|---|---|---|---|
| ARI | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| ARI | Full vs Occ-CC | +0.2487 | 0 | 0.0938 | Full |
| ARI | Full vs IZGC-NoZP | +1.0000 | 0 | 0.0938 | Full |
| BF | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| BF | Full vs Occ-CC | +0.1987 | 0 | 0.0938 | Full |
| BF | Full vs IZGC-NoZP | +0.1904 | 0 | 0.0938 | Full |
| IoU_pen | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| IoU_pen | Full vs Occ-CC | +0.2475 | 0 | 0.0938 | Full |
| IoU_pen | Full vs IZGC-NoZP | +0.2722 | 0 | 0.0938 | Full |
| HD95 | Full vs IZGC-Uniform | +0.0000 | 0 | 1 | IZGC-Uniform |
| HD95 | Full vs Occ-CC | -2.7439 | 0 | 0.0938 | Full |
| HD95 | Full vs IZGC-NoZP | -4.8169 | 0 | 0.0938 | Full |
