# Boundary-quality experiment

Evaluates whether the regions returned by a method match the *true* boundaries
of the generating geometry, which label-based indices such as ARI cannot
measure.

## Why an extra benchmark

The 12 classic benchmarks (Flame, Spiral, Jain, ...) provide points and labels
only.  Reconstructing a "true" boundary from those labels with an alpha shape
or a convex hull would make the evaluation circular: the method whose output is
closest to the reconstruction wins by construction.  Every scene here is
therefore defined by the polygon used to *generate* the points, so the
reference boundary is analytic.

## Six scenes in three families

| Scene | Family | What it probes |
|---|---|---|
| `nonconvex_c` | A non-convex | a C-shaped ring whose open side is filled by cluster 2: a convex or linearly separable region model must fail |
| `nonconvex_u` | A non-convex | a U-shaped block with cluster 2 in the trough between its arms |
| `gap_4` | B narrow gap | two irregular blobs 4.0 units apart |
| `gap_2` | B narrow gap | the same pair 2.0 units apart, i.e. about one inter-point spacing (spurious bridging) |
| `density_3` | C heterogeneous | mean density ratio 2.94 between clusters, plus a within-cluster core/rim gradient |
| `density_8` | C heterogeneous | mean density ratio 8.27, same geometry family |

Each cluster holds 300-500 points (the exact per-cluster counts are written to
`scene_manifest.json`).  Family A and B are sampled at ONE common
points-per-area rate, so a non-convex or narrow-gap test measures geometry
rather than a density contrast; family C is the only one with a deliberate
density contrast.  The narrow gap is calibrated on the real geometry: the two
polygons are translated until their closest-point distance equals the nominal
value, which is not the same as the centre-to-centre arithmetic for irregular
outlines.

## Protocol

1. **Parameter search exactly as in the paper.**  Search ranges are those of
   supplementary Table S4, step sizes those of
   `algorithm_comparison/run_all.py`; the objective is ARI, the paper's own
   `OPTIMIZE_METRIC`.  IZGC searches only the grid step,
   $\Delta_g \in [0.5, 5]$ with step 0.5, at the published $R=30$, $\theta=5$.
   DBSCAN sweeps 2,450 configurations, CLIQUE 4,850, BANG 987, GMM 44.  The
   search runs on validation seed 9001, which is never reported, and ARI never
   looks at a boundary, so the boundary scores cannot have been tuned.

   | method | parameters swept |
   |---|---|
   | IZGC | $\Delta_g$ 0.5:0.5:5.0 (R = 30, theta = 5 fixed) |
   | K-means++ | k fixed to the true count |
   | GMM | covariance {full, tied, diag, spherical} x n_init 1:5:50 |
   | DBSCAN | eps 1:1:50, min_samples 2:1:50 |
   | CLIQUE | intervals 4:1:100, density threshold 1:1:50 |
   | BANG | levels 4:1:50, density threshold 0.01:0.05:1 |
   | HDBSCAN | min_cluster_size 2:2:100, min_samples 1:2:19 (epsilon = 0) |

2. **One representation for all methods.**  IZGC contributes its own accepted
   contours; point-label methods are polygonised with the same alpha shape,
   whose alpha is chosen on the validation seed by area agreement (IoU) so the
   baselines obtain an outline of their own region rather than a crippled one.
   Boundary F1 and HD95 are computed on the boundary curves, IoU on the
   enclosed areas.

3. **Common geometry.**  One grid (1 unit), one projection, one boundary
   tolerance (1.5 units, i.e. 1.06 % of the scene diagonal); tolerance
   sensitivity at 1.0 / 1.5 / 2.5 units is reported alongside.

4. **Extra and missed regions cost.**  Matching is Hungarian on IoU.  In the
   reported `IoU_pen` the denominator contains all ground-truth area plus the
   area of unmatched predicted regions, and unmatched ground-truth boundary
   points stay in the recall term, so neither over- nor under-segmentation is
   free.

## Metrics

| Metric | Meaning | Better |
|---|---|---|
| `BF` | Boundary F1 within tolerance, boundary curves only | higher |
| `BPrec`, `BRec` | its precision and recall components | higher |
| `HD95pct` | 95th-percentile symmetric Hausdorff distance, % of the scene diagonal | lower |
| `IoU_pen` | penalised IoU over matched and unmatched regions | higher |
| `k_pred`, `extra`, `missed` | predicted count and the two error types | - |

## Ablation

| Configuration | Automatic zero-value points | Contours |
|---|---|---|
| `IZGC-Full` | yes | yes |
| `IZGC-NoZP` | no | yes |

`IZGC-NoZP` overrides `generate_virtual_points` in a subclass, so the released
algorithm is untouched.  The manual-barrier arm is not used here: none of the
six scenes contains a hard barrier, so it would duplicate `IZGC-Full`.

## Files

```
scene_gen.py           six scenes, analytic polygons, manifest
regions.py             grid, rasterisation, alpha shapes, Hungarian matching
metrics.py             Boundary F1, HD95, IoU (penalised and matched)
adapters.py            uniform method interface, ablation subclass, paper grids
obstacle_dbscan.py     OD-DBSCAN: raster geodesic distance + DBSCAN (E4)
run_boundary.py        parameter search -> frozen parameters -> test seeds
summarise_boundary.py  tables, Friedman, paired Wilcoxon (Holm)
plot_boundary.py       qualitative figure
results_boundary.csv   one row per scene x seed x method
params_selected.json   frozen parameters per scene and method
alpha_selected.json    alpha of the shared polygonisation per scene
scene_manifest.json    per-cluster counts, areas, densities, gap widths
```

## Run

```bash
python scene_gen.py                            # print the six scenes
python run_boundary.py --seeds 20 --workers 12 # search + evaluation
python summarise_boundary.py
python plot_boundary.py
```

Runtime: the parameter search dominates (5.0 x 10^4 configurations); on 12
worker processes it takes about 15-20 minutes, after which the results are
cached in `params_selected.json`.

## Notes on scale

Coordinates are already in a fixed 0-100 square, matching the normalisation the
manuscript uses for every baseline, so the paper's parameter ranges apply
without rescaling.  `uniform_scale` implements the single-factor rescaling
`s = 100 / max(range_x, range_y)` for external data, which preserves distances
and aspect ratio.
   | Barrier scenes (v8) | `barrier_scenes8.py`: roads/river/lake/passage as compound shapes, v5 sampling |
   | Barrier grid search (v8) | `_sweep_v8.py` (Delta_g x min_size), `_tune_od_v8.py` (eps x min_samples) |
   | Barrier runner (v8) | `_main_v8.py`: contour / alpha / OD / blind on 20 seeds |
   | Kernel-radius probe (v8) | `_probe_v8_R.py`: R 12-30, F1 bit-identical, the standoff is not a bandwidth artefact |
   | Zero-band offset probe (v8) | `_probe_zero_offset8.py`: sweep the band along the shoreline normal, `_fig_v8_zero_offset.py` draws it |
   | Step x offset plane (v8) | `_scan_dg_delta8.py`: Delta_g 1.55-2.10 x offset -1.0..+0.25, `_fig_v8_dg_delta.py` draws it |
   | Step sweep 1-5 (v9) | `_sweep_v9.py`: Delta_g 1.0-5.0 on four scenes, both representations |
   | Baseline tuning (v9) | `_tune_base9.py`: five baselines, F1 subject to ARI >= 0.95 |
   | Geodesic families (v9) | `baselines_geodesic.py`: OPTICS, average-link, spectral on the OD metric |
   | Uniform-step rerun (v9) | `_main_v9_uniform.py`: both IZGC rows at Delta_g 1.80, so only the boundary rule differs |
   | Lattice-spacing probe (v9) | `_probe_db_v9.py`: Delta_b 0.03-1.40 on the compound scenes |
   | Barrier runner (v9) | `_main_v9.py`: seven configurations on 20 seeds |
   | Summaries (v9) | `_sum_v9.py`, `_fig_v9_dg.py`, `_fig_v9_metrics.py` |
   | Barrier figures (v8) | `_fig_v8_scenes.py`, `_fig_v8_metrics.py`, `_diag_v8.py` |
   | Barrier scenes (v5) | `barrier_scenes5.py`: v4 cases, density-normalised, fixed zero spacing |
   | Barrier runner (v5) | `barrier_experiment_v5.py`: Delta_g sweep 1.0-4.0 step 0.001 |
   | Barrier figures (v5) | `_fig_scenes5.py`, `_fig_sweep5.py`, `_fig_zeros_contour5.py`: scenes, sweep, zeros and induced boundary |
   | Alpha ablation | `_alpha_izgc5.py`, `_alpha_od5.py`: both methods with the same `_polygonise` boundary, 1/alpha 4-40 |
   | Alpha sweep of Delta_g | `_scan_dg_alpha_fixed.py`: Delta_g 1-4 with alpha frozen at 0.05, scene cached per seed, paired test against OD |
   | Alpha sweep summary | `_summarise_dgafix.py` merges the coarse and fine passes; `_fig_sweep_alpha.py` draws the response curves |
   | Barrier scenes (v4) | `barrier_scenes4.py`: roads/river/lake/bridge, zeros along the obstacle |
   | Barrier runner (v4) | `barrier_experiment_v4.py`: 1.2-2.6 sweep, BF objective on the passage |
   | Barrier scenes (v3) | `barrier_scenes3.py`: reservoir/lagoon/offset/jog, 24x12 bays (superseded) |
   | Barrier runner (v3) | `barrier_experiment_v3.py`: IZGC+barrier vs OD-DBSCAN only |
   | Barrier scenes (v2) | `barrier_scenes2.py`: dendritic/bay/junction/delta (superseded) |
   | Barrier runner (v2) | `barrier_experiment_v2.py`: same runner on the v2 set (superseded) |
