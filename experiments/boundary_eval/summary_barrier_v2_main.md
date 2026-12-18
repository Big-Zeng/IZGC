# Barrier constraint experiment, dendritic set

4 families x 20 seeds, r_b = 0.1 (Delta_b = 0.1 Delta_g).

CVR = share of intra-cluster point pairs on different banks;
BOR = share of the water body covered by a reconstructed region.

| method | Dendritic | Bay | Junction | Delta | BOR (%) | ARI | BF | IoU | noise (%) |
|---|---|---|---|---|---|---|---|---|---|
| IZGC | 50.0 | 49.9 | 60.4 | 49.9 | 62.9 | 0.001 | 0.547 | 0.389 | 0.00 |
| IZGC+barrier | 0.1 | 0.1 | 0.4 | 0.2 | 17.3 | 0.955 | 0.743 | 0.710 | 0.00 |
| OD-DBSCAN | 0.0 | 0.0 | 0.3 | 0.1 | 59.0 | 0.995 | 0.735 | 0.743 | 0.00 |

## Per family

| family | method | CVR (%) | BOR (%) | ARI | BF | IoU | HD95 | k_pred | s |
|---|---|---|---|---|---|---|---|---|---|
| reservoir | IZGC | 50.0 | 66.0 | 0.000 | 0.505 | 0.391 | 11.20 | 1.0 | 1.32 |
| reservoir | IZGC+barrier | 0.1 | 19.3 | 0.942 | 0.760 | 0.726 | 1.92 | 2.6 | 6.85 |
| reservoir | OD-DBSCAN | 0.0 | 72.3 | 0.998 | 0.654 | 0.769 | 9.60 | 2.0 | 2.35 |
| bay | IZGC | 49.9 | 65.8 | 0.001 | 0.541 | 0.380 | 11.55 | 1.1 | 1.42 |
| bay | IZGC+barrier | 0.1 | 13.5 | 0.980 | 0.711 | 0.716 | 2.46 | 2.3 | 4.79 |
| bay | OD-DBSCAN | 0.0 | 55.5 | 0.997 | 0.791 | 0.728 | 6.23 | 2.0 | 2.73 |
| junction | IZGC | 60.4 | 56.9 | 0.000 | 0.563 | 0.393 | 9.53 | 1.0 | 1.43 |
| junction | IZGC+barrier | 0.4 | 18.9 | 0.952 | 0.757 | 0.692 | 2.31 | 3.6 | 5.43 |
| junction | OD-DBSCAN | 0.3 | 49.4 | 0.995 | 0.764 | 0.736 | 6.87 | 3.0 | 2.00 |
| delta | IZGC | 49.9 | 47.5 | 0.004 | 0.578 | 0.391 | 7.74 | 1.4 | 1.33 |
| delta | IZGC+barrier | 0.2 | 17.6 | 0.946 | 0.743 | 0.706 | 2.20 | 2.9 | 4.91 |
| delta | OD-DBSCAN | 0.1 | 54.7 | 0.991 | 0.731 | 0.739 | 8.28 | 2.1 | 2.38 |
