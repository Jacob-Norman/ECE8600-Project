% main.m - YCbCr cutoff sweep and best-filter application
% Tests multiple filter types (ideal, gaussian, butterworth n=1,2,4)
% over combinations of Y and C cutoffs, computes PSNR vs cutoff
% and applies best-per-batch and best-average filters, saving results.

clear; clc; close all;

%% PARAMETERS
dataset_path = 'Mi3_Dataset/Mi3_Aligned';

% Find available batches automatically
batches = dir(fullfile(dataset_path, 'Batch_*'));
if isempty(batches)
    error('No Batch_* folders found under %s', dataset_path);
end
num_batches = numel(batches);

% Filter types to test (treat Butterworth orders as distinct types)
% Removed 'ideal' per user request (was low-performing)
filter_types = {'gaussian', 'butterworth_n1', 'butterworth_n2', 'butterworth_n4'};
num_filters = length(filter_types);

% (Y/C cutoff grids defined below)
% Cutoff grids
% Y channel: 4 samples between 0.10 and 0.20
Y_cutoffs = linspace(0.11, 0.19, 7);
% C channels (Cb/Cr share same cutoff): 3 samples between 0.005 and 0.02
C_cutoffs = linspace(0.015, 0.035, 6);
num_Y = length(Y_cutoffs);
num_C = length(C_cutoffs);

% Results folder
results_root = 'results';
if ~exist(results_root, 'dir')
    mkdir(results_root);
end

%% PREALLOCATE storage for full sweep results
total_rows = num_batches * num_filters * num_Y * num_C;
row_idx = 1;
Batch = zeros(total_rows,1);
FilterIdx = zeros(total_rows,1);
FilterName = cell(total_rows,1);
Ycut = zeros(total_rows,1);
Ccut = zeros(total_rows,1);
PSNR = zeros(total_rows,1);
PSNR_control = zeros(total_rows,1);

fprintf('Beginning sweep: %d batches x %d filters x %d Y x %d C = %d runs\n', ...
    num_batches, num_filters, num_Y, num_C, total_rows);

%% SWEEP: iterate all batches and parameter combinations
for b = 1:num_batches
    batch_name = batches(b).name;
    batch_num = sscanf(batch_name, 'Batch_%d');
    fprintf('\nProcessing %s (batch %d)\n', batch_name, batch_num);

    % Load images and ensure RGB for consistent PSNR calculation
    [noisy_in, ref_in] = load_dataset(dataset_path, batch_num);
    if ndims(noisy_in) == 2
        noisy_rgb = repmat(noisy_in, [1,1,3]);
    else
        noisy_rgb = noisy_in;
    end
    if ndims(ref_in) == 2
        ref_rgb = repmat(ref_in, [1,1,3]);
    else
        ref_rgb = ref_in;
    end

    % Control PSNR of the unfiltered noisy image vs reference
    control_psnr = compute_psnr(noisy_rgb, ref_rgb);

    % Convert noisy to YCbCr channels for filtering
    noisy_ycbcr = rgb2ycbcr(noisy_rgb);
    noisy_Y = noisy_ycbcr(:,:,1);
    noisy_Cb = noisy_ycbcr(:,:,2);
    noisy_Cr = noisy_ycbcr(:,:,3);

    % Convert ref to RGB/YCbCr for final PSNR comparison
    ref_ycbcr = rgb2ycbcr(ref_rgb);

    % Loop filter types
    for f = 1:num_filters
        f_name = filter_types{f};
        % Determine filter base type and order
        if startsWith(f_name, 'butterworth')
            base_type = 'butterworth';
            if contains(f_name, 'n1')
                order = 1;
            elseif contains(f_name, 'n2')
                order = 2;
            else
                order = 4;
            end
        else
            base_type = f_name; order = [];
        end

        % Loop cutoffs for Y and C (Cb/Cr use same cutoff)
        for yi = 1:num_Y
            yc = Y_cutoffs(yi);
            % Design H for Y channel later per size
            for ci = 1:num_C
                cc = C_cutoffs(ci);

                % Design filters for Y and for C channels (same image size)
                img_size = size(noisy_Y);
                if strcmp(base_type, 'butterworth')
                    H_Y = design_filter(img_size, yc, base_type, order);
                    H_C = design_filter(img_size, cc, base_type, order);
                else
                    H_Y = design_filter(img_size, yc, base_type);
                    H_C = design_filter(img_size, cc, base_type);
                end

                % Apply filters per-channel (2D)
                Y_f = apply_filter_fft(noisy_Y, H_Y);
                Cb_f = apply_filter_fft(noisy_Cb, H_C);
                Cr_f = apply_filter_fft(noisy_Cr, H_C);

                % Reconstruct into RGB for PSNR evaluation
                out_ycbcr = noisy_ycbcr; % copy to keep other channels
                out_ycbcr(:,:,1) = Y_f;
                out_ycbcr(:,:,2) = Cb_f;
                out_ycbcr(:,:,3) = Cr_f;
                filtered_rgb = ycbcr2rgb(out_ycbcr);
                % Clip to [0,1]
                filtered_rgb = min(max(filtered_rgb,0),1);

                % Compute PSNR between filtered and reference (RGB-aware)
                psnr_val = compute_psnr(filtered_rgb, ref_rgb);

                % Store results row
                Batch(row_idx) = batch_num;
                FilterIdx(row_idx) = f;
                FilterName{row_idx} = f_name;
                Ycut(row_idx) = yc;
                Ccut(row_idx) = cc;
                PSNR(row_idx) = psnr_val;
                PSNR_control(row_idx) = control_psnr;
                row_idx = row_idx + 1;
            end
        end
    end

    fprintf('Completed sweep for %s (control PSNR %.2f dB)\n', batch_name, control_psnr);
end

% Trim in case of any mismatch
n_filled = row_idx - 1;
Batch = Batch(1:n_filled);
FilterIdx = FilterIdx(1:n_filled);
FilterName = FilterName(1:n_filled);
Ycut = Ycut(1:n_filled);
Ccut = Ccut(1:n_filled);
PSNR = PSNR(1:n_filled);
PSNR_control = PSNR_control(1:n_filled);

%% Save full results to CSV
T = table(Batch, FilterIdx, FilterName, Ycut, Ccut, PSNR, PSNR_control);
csv_path = fullfile(results_root, 'full_results.csv');
writetable(T, csv_path);
fprintf('Saved full results to %s\n', csv_path);

%% Compute average PSNR statistics for plotting
% mean across batches and the other cutoff dimension
% For Y-plot: for each filter and Ycut, average over batches and all Ccut
mean_psnr_Y = zeros(num_filters, num_Y);
for f = 1:num_filters
    for yi = 1:num_Y
        rows = FilterIdx==f & abs(Ycut - Y_cutoffs(yi))<1e-12;
        mean_psnr_Y(f, yi) = mean(PSNR(rows));
    end
end

% For C-plot: for each filter and Ccut, average over batches and all Ycut
mean_psnr_C = zeros(num_filters, num_C);
for f = 1:num_filters
    for ci = 1:num_C
        rows = FilterIdx==f & abs(Ccut - C_cutoffs(ci))<1e-12;
        mean_psnr_C(f, ci) = mean(PSNR(rows));
    end
end

%% Plot and save Y and C PSNR plots
colors = lines(num_filters);
% Y plot
hY = figure('Visible','off'); hold on; grid on;
legend_entries = cell(1,num_filters);
for f = 1:num_filters
    plot(Y_cutoffs, mean_psnr_Y(f,:), '-o', 'Color', colors(f,:), 'LineWidth', 2);
    legend_entries{f} = filter_types{f};
end
xlabel('Y Cutoff'); ylabel('Average PSNR (dB)');
title('Average PSNR vs Y Cutoff (averaged over C and batches)');
legend(legend_entries, 'Location','best');
outY = fullfile(results_root, 'psnr_vs_Y.png');
saveas(hY, outY);
close(hY);
fprintf('Saved Y PSNR plot to %s\n', outY);

% C plot
hC = figure('Visible','off'); hold on; grid on;
for f = 1:num_filters
    plot(C_cutoffs, mean_psnr_C(f,:), '-o', 'Color', colors(f,:), 'LineWidth', 2);
end
xlabel('C (Cb/Cr) Cutoff'); ylabel('Average PSNR (dB)');
title('Average PSNR vs C Cutoff (averaged over Y and batches)');
legend(legend_entries, 'Location','best');
outC = fullfile(results_root, 'psnr_vs_C.png');
saveas(hC, outC);
close(hC);
fprintf('Saved C PSNR plot to %s\n', outC);

%% Determine best-average filter
% Find best entry in mean_psnr_Y across filters and Y cutoffs
[max_val, lin_idx] = max(mean_psnr_Y(:));
[f_best_idx, y_best_idx] = ind2sub(size(mean_psnr_Y), lin_idx);
filter_best_name = filter_types{f_best_idx};
y_best = Y_cutoffs(y_best_idx);

% For this filter and Y cutoff, find best C cutoff (average over batches and Y matches y_best)
% Compute mean PSNR across batches for each C cutoff where filter matches and Y==y_best
mean_for_C = zeros(1, num_C);
for ci = 1:num_C
    rows = FilterIdx==f_best_idx & abs(Ycut - y_best) < 1e-12 & abs(Ccut - C_cutoffs(ci))<1e-12;
    mean_for_C(ci) = mean(PSNR(rows));
end
[~, c_best_idx] = max(mean_for_C);
c_best = C_cutoffs(c_best_idx);

% Save best-average filter info
best_txt = fullfile(results_root, 'best_average_filter.txt');
% Compute average control (noisy) PSNR across unique batches
[ub, ia] = unique(Batch, 'stable');
control_per_batch = PSNR_control(ia);
avg_control_psnr = mean(control_per_batch);

fid = fopen(best_txt, 'w');
fprintf(fid, 'Best average filter (selected from Y plot):\n');
fprintf(fid, 'Filter: %s\nY cutoff: %.8f\nC cutoff: %.8f\nAverage PSNR (Y best): %.4f dB\n\n', filter_best_name, y_best, c_best, max_val);
fprintf(fid, 'Average control (noisy) PSNR across all batches: %.4f dB\n', avg_control_psnr);
fclose(fid);
fprintf('Saved best-average filter info to %s\n', best_txt);

%% Second pass: apply per-batch best and overall-best filters, save images
for b = 1:num_batches
    batch_name = batches(b).name;
    batch_num = sscanf(batch_name, 'Batch_%d');
    fprintf('\nApplying selected filters to %s (batch %d)\n', batch_name, batch_num);

    % Load and prepare images
    [noisy_in, ref_in] = load_dataset(dataset_path, batch_num);
    if ndims(noisy_in) == 2
        noisy_rgb = repmat(noisy_in, [1,1,3]);
    else
        noisy_rgb = noisy_in;
    end
    if ndims(ref_in) == 2
        ref_rgb = repmat(ref_in, [1,1,3]);
    else
        ref_rgb = ref_in;
    end
    noisy_ycbcr = rgb2ycbcr(noisy_rgb);
    noisy_Y = noisy_ycbcr(:,:,1);
    noisy_Cb = noisy_ycbcr(:,:,2);
    noisy_Cr = noisy_ycbcr(:,:,3);

    % Extract rows for this batch and find batch-specific best
    rows_batch = find(Batch == batch_num);
    [~, idx_local_max] = max(PSNR(rows_batch));
    best_row_idx = rows_batch(idx_local_max);
    % batch-best parameters
    batch_best_filter_idx = FilterIdx(best_row_idx);
    batch_best_filter_name = FilterName{best_row_idx};
    batch_best_Y = Ycut(best_row_idx);
    batch_best_C = Ccut(best_row_idx);
    batch_best_psnr = PSNR(best_row_idx);
    batch_control_psnr = PSNR_control(best_row_idx);

    % overall-best (from earlier)
    overall_filter_idx = f_best_idx;
    overall_filter_name = filter_best_name;
    overall_Y = y_best;
    overall_C = c_best;
    % compute PSNR for overall filter on this batch
    % design filters
    img_size = size(noisy_Y);
    if startsWith(overall_filter_name, 'butterworth')
        if contains(overall_filter_name,'n1'), ord = 1; elseif contains(overall_filter_name,'n2'), ord=2; else ord=4; end
        H_Y_over = design_filter(img_size, overall_Y, 'butterworth', ord);
        H_C_over = design_filter(img_size, overall_C, 'butterworth', ord);
    else
        H_Y_over = design_filter(img_size, overall_Y, overall_filter_name);
        H_C_over = design_filter(img_size, overall_C, overall_filter_name);
    end
    % apply
    Y_over = apply_filter_fft(noisy_Y, H_Y_over);
    Cb_over = apply_filter_fft(noisy_Cb, H_C_over);
    Cr_over = apply_filter_fft(noisy_Cr, H_C_over);
    out_ycbcr = noisy_ycbcr; out_ycbcr(:,:,1)=Y_over; out_ycbcr(:,:,2)=Cb_over; out_ycbcr(:,:,3)=Cr_over;
    filtered_overall_rgb = min(max(ycbcr2rgb(out_ycbcr),0),1);
    overall_psnr = compute_psnr(filtered_overall_rgb, ref_rgb);

    % Prepare list of filters to save: batch-best and overall-best (avoid duplicate)
    to_save = {};
    to_save_psnr = [];
    to_save_control = [];
    to_save_names = {};

    % Add batch-best
    to_save{end+1} = struct('filter_idx', batch_best_filter_idx, 'filter_name', batch_best_filter_name, 'Y', batch_best_Y, 'C', batch_best_C);
    to_save_psnr(end+1) = batch_best_psnr;
    to_save_control(end+1) = batch_control_psnr;
    to_save_names{end+1} = sprintf('batch_best_%s_cY%.3f_cC%.3f', batch_best_filter_name, batch_best_Y, batch_best_C);

    % Add overall-best if different
    if ~(batch_best_filter_idx == overall_filter_idx && abs(batch_best_Y - overall_Y)<1e-12 && abs(batch_best_C - overall_C)<1e-12)
        to_save{end+1} = struct('filter_idx', overall_filter_idx, 'filter_name', overall_filter_name, 'Y', overall_Y, 'C', overall_C);
        to_save_psnr(end+1) = overall_psnr;
        to_save_control(end+1) = batch_control_psnr;
        to_save_names{end+1} = sprintf('overall_best_%s_cY%.3f_cC%.3f', overall_filter_name, overall_Y, overall_C);
    end

    % Create output folder for this batch
    out_batch_dir = fullfile(results_root, sprintf('batch_%03d', batch_num));
    if ~exist(out_batch_dir, 'dir')
        mkdir(out_batch_dir);
    end

    % For each selected filter, reconstruct filtered image and save full-resolution image
    for sidx = 1:length(to_save)
        sel = to_save{sidx};
        fname_tag = to_save_names{sidx};

        % design filter for selection
        if startsWith(sel.filter_name, 'butterworth')
            if contains(sel.filter_name,'n1'), ord = 1; elseif contains(sel.filter_name,'n2'), ord=2; else ord=4; end
            H_Y_sel = design_filter(img_size, sel.Y, 'butterworth', ord);
            H_C_sel = design_filter(img_size, sel.C, 'butterworth', ord);
        else
            H_Y_sel = design_filter(img_size, sel.Y, sel.filter_name);
            H_C_sel = design_filter(img_size, sel.C, sel.filter_name);
        end

        Y_sel = apply_filter_fft(noisy_Y, H_Y_sel);
        Cb_sel = apply_filter_fft(noisy_Cb, H_C_sel);
        Cr_sel = apply_filter_fft(noisy_Cr, H_C_sel);
        out_ycbcr = noisy_ycbcr; out_ycbcr(:,:,1)=Y_sel; out_ycbcr(:,:,2)=Cb_sel; out_ycbcr(:,:,3)=Cr_sel;
        filtered_sel_rgb = min(max(ycbcr2rgb(out_ycbcr),0),1);
        sel_psnr = compute_psnr(filtered_sel_rgb, ref_rgb);

        % Save filtered image at full resolution
        outimg = fullfile(out_batch_dir, [fname_tag, '.png']);
        imwrite(filtered_sel_rgb, outimg);

        % Save batch results text file summarizing PSNRs and selections
        results_txt = fullfile(out_batch_dir, 'results.txt');
        fid = fopen(results_txt, 'w');
        fprintf(fid, 'Batch %03d results\n', batch_num);
        fprintf(fid, 'Control (noisy) PSNR: %.6f dB\n\n', batch_control_psnr);
        fprintf(fid, 'Batch-best filter:\n');
        fprintf(fid, '  Filter: %s\n  Y cutoff: %.8f\n  C cutoff: %.8f\n  PSNR: %.6f dB\n\n', batch_best_filter_name, batch_best_Y, batch_best_C, batch_best_psnr);
        fprintf(fid, 'Overall-best filter (from averages):\n');
        fprintf(fid, '  Filter: %s\n  Y cutoff: %.8f\n  C cutoff: %.8f\n  PSNR on this batch: %.6f dB\n', overall_filter_name, overall_Y, overall_C, overall_psnr);
        fclose(fid);

        fprintf('Saved filtered image: %s (PSNR=%.2f dB). Saved %s\n', outimg, sel_psnr, results_txt);
    end

    fprintf('Batch %03d: completed saving selected images and results.txt.\n', batch_num);
end

fprintf('\nAll batches processed. Results are in %s\n', results_root);