function dpc_batch_utm(city_csv, out_csv, kk_lo, kk_hi, k_list)
% Batch DPC-FWSN over a parameter grid on the UTM coordinates.
%
% Each MATLAB start-up costs ~20 s, so the whole grid is swept inside a single
% session. Every parameter pair is flushed to disk immediately, because one
% Changsha run takes ~160 s (the algorithm builds a full O(n^2) distance
% matrix) and a crash must not discard the completed work.
%
% Output rows: n_clusters,k,label_1,label_2,...  (labels -1..n_clusters)

data = readmatrix(city_csv);
ks = str2num(k_list);  %#ok<ST2NM>

fid = fopen(out_csv, 'w');
for KK = kk_lo:kk_hi
    for k = ks
        try
            labels = run_algorithm_pr_unsupervised(data, KK, k);
            fprintf(fid, '%d,%d,%s\n', KK, k, strjoin(string(labels(:)'), ','));
        catch ME
            fprintf(fid, '%d,%d,ERR\n', KK, k);
            fprintf('  KK=%d k=%d failed: %s\n', KK, k, ME.message);
        end
        fclose(fid);
        fid = fopen(out_csv, 'a');
        fprintf('  KK=%d k=%d done\n', KK, k);
    end
end
fclose(fid);
fprintf('all done\n');
end
