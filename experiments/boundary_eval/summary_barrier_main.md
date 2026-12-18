# Barrier constraint experiment (4 families x 20 seeds, r_b = 0.1)

CVR = share of intra-cluster point pairs on opposite sides (open barriers);
BOR = share of the water body covered by a reconstructed region (canal).

| method | wall | river | canal | gate | canal BOR | ARI | BF | noise (%) |
|---|---|---|---|---|---|---|---|---|
| K-means++ | 49.9 | 39.3 | 37.6 | 49.9 | 59.9 | 0.114 | 0.658 | 0.00 |
| GMM | 49.7 | 39.6 | 35.9 | 49.7 | 60.0 | 0.125 | 0.660 | 0.00 |
| DBSCAN | 41.6 | 37.7 | 15.9 | 41.6 | 24.3 | 0.179 | 0.490 | 10.11 |
| Occ-CC | 37.3 | 34.0 | 32.9 | 37.3 | 49.9 | 0.142 | 0.505 | 5.10 |
| IZGC | 49.9 | 50.0 | 49.5 | 49.1 | 60.2 | 0.005 | 0.440 | 0.00 |
| IZGC+barrier | 4.5 | 6.1 | 0.5 | 37.7 | 16.8 | 0.730 | 0.649 | 0.00 |
| HDBSCAN | 41.3 | 33.8 | 12.2 | 41.3 | 39.2 | 0.242 | 0.527 | 14.50 |
| OD-DBSCAN | 3.9 | 2.0 | 0.0 | 27.9 | 35.3 | 0.772 | 0.848 | 3.84 |

## Per family

| family | method | CVR (%) | ARI | BF | noise (%) | k_pred |
|---|---|---|---|---|---|---|
| wall | K-means++ | 49.9 | 0.001 | 0.648 | 0.00 | 2.0 |
| wall | GMM | 49.7 | 0.005 | 0.646 | 0.00 | 2.0 |
| wall | DBSCAN | 41.6 | 0.078 | 0.440 | 9.10 | 6.2 |
| wall | Occ-CC | 37.3 | 0.083 | 0.430 | 6.23 | 15.3 |
| wall | IZGC | 49.9 | 0.000 | 0.252 | 0.00 | 1.0 |
| wall | IZGC+barrier | 4.5 | 0.912 | 0.561 | 0.00 | 2.0 |
| wall | HDBSCAN | 41.3 | 0.084 | 0.485 | 12.35 | 3.5 |
| wall | OD-DBSCAN | 3.9 | 0.923 | 0.968 | 0.00 | 2.0 |
| river | K-means++ | 39.3 | 0.215 | 0.679 | 0.00 | 2.0 |
| river | GMM | 39.6 | 0.210 | 0.676 | 0.00 | 2.0 |
| river | DBSCAN | 37.7 | 0.128 | 0.455 | 9.10 | 6.2 |
| river | Occ-CC | 34.0 | 0.098 | 0.436 | 6.23 | 15.3 |
| river | IZGC | 50.0 | 0.000 | 0.389 | 0.00 | 1.0 |
| river | IZGC+barrier | 6.1 | 0.873 | 0.680 | 0.00 | 2.0 |
| river | HDBSCAN | 33.8 | 0.116 | 0.358 | 29.86 | 3.3 |
| river | OD-DBSCAN | 2.0 | 0.941 | 0.974 | 1.03 | 2.0 |
| canal | K-means++ | 37.6 | 0.240 | 0.658 | 0.00 | 2.0 |
| canal | GMM | 35.9 | 0.280 | 0.673 | 0.00 | 2.0 |
| canal | DBSCAN | 15.9 | 0.432 | 0.623 | 13.12 | 3.2 |
| canal | Occ-CC | 32.9 | 0.304 | 0.723 | 1.71 | 4.4 |
| canal | IZGC | 49.5 | 0.000 | 0.660 | 0.00 | 1.0 |
| canal | IZGC+barrier | 0.5 | 0.965 | 0.874 | 0.00 | 2.3 |
| canal | HDBSCAN | 12.2 | 0.684 | 0.782 | 3.45 | 2.2 |
| canal | OD-DBSCAN | 0.0 | 1.000 | 0.919 | 0.00 | 2.0 |
| gate | K-means++ | 49.9 | 0.001 | 0.648 | 0.00 | 2.0 |
| gate | GMM | 49.7 | 0.005 | 0.646 | 0.00 | 2.0 |
| gate | DBSCAN | 41.6 | 0.078 | 0.440 | 9.10 | 6.2 |
| gate | Occ-CC | 37.3 | 0.083 | 0.430 | 6.23 | 15.3 |
| gate | IZGC | 49.1 | 0.020 | 0.458 | 0.00 | 4.0 |
| gate | IZGC+barrier | 37.7 | 0.170 | 0.482 | 0.00 | 7.0 |
| gate | HDBSCAN | 41.3 | 0.084 | 0.485 | 12.35 | 3.5 |
| gate | OD-DBSCAN | 27.9 | 0.225 | 0.532 | 14.31 | 4.3 |
