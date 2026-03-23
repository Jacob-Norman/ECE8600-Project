function create_figures(dataset_path, results_root)
% CREATE_FIGURES  Build report figures for batch_001 and filter responses
%   create_figures() uses defaults. Outputs saved to `results/`.

if nargin < 1 || isempty(dataset_path)
    dataset_path = fullfile('Mi3_Dataset','Mi3_Aligned');
end
if nargin < 2 || isempty(results_root)
    results_root = 'results';
end
if ~exist(results_root, 'dir'), mkdir(results_root); end

% --- Figure 1: noisy image (Batch 001) and its FFT magnitude ---
noisy_path = fullfile(dataset_path, 'Batch_001', 'IMG_001_noisy.bmp');
if ~exist(noisy_path, 'file')
    error('Noisy image not found: %s', noisy_path);
end
I = im2double(imread(noisy_path));
if ndims(I) == 3
    Igray = rgb2gray(I);
else
    Igray = I;
end

h1 = figure('Name','Batch 001 image and FFT','NumberTitle','off');
subplot(1,2,1);
imshow(I); title('Noisy Image (Batch 001)');

% Compute centered FFT magnitude (log compressed)
F = fftshift(fft2(Igray));
mag = log(1 + abs(F));
subplot(1,2,2);
imagesc(mag); axis image off; colormap(gca, gray); colorbar;
title('FFT magnitude (log)');

out1 = fullfile(results_root, 'batch001_image_and_fft.png');
saveas(h1, out1);
fprintf('Saved %s\n', out1);

% --- Figure 2: Frequency responses of LPFs ---
% Use image size as reference for frequency grid
img_sz = size(Igray);
if numel(img_sz) > 2, img_sz = img_sz(1:2); end
cutoff = 0.15; % example cutoff for visualization

H_ideal = get_filter(img_sz, cutoff, 'ideal');
H_gauss = get_filter(img_sz, cutoff, 'gaussian');

H_bw1 = get_filter(img_sz, cutoff, 'butterworth', 1);
H_bw2 = get_filter(img_sz, cutoff, 'butterworth', 2);
H_bw4 = get_filter(img_sz, cutoff, 'butterworth', 4);

% Arrange plots in 2x3: top row = Ideal, Gaussian, (blank/info); bottom row = BW n=1, n=2, n=4
h2 = figure('Name','LPF Frequency Responses','NumberTitle','off');
% Top-left: Ideal
subplot(2,3,1); imagesc(fftshift(H_ideal)); axis image off; colormap(gca, hot); colorbar; title('Ideal LPF');
% Top-middle: Gaussian
subplot(2,3,2); imagesc(fftshift(H_gauss)); axis image off; colormap(gca, hot); colorbar; title('Gaussian LPF');
% Top-right: show cutoff info
subplot(2,3,3); axis off; text(0.5,0.5,sprintf('Cutoff = %.3f (normalized)\nWhite = passband', cutoff), 'HorizontalAlignment','center', 'FontSize', 11);

% Bottom row: three Butterworth responses
subplot(2,3,4); imagesc(fftshift(H_bw1)); axis image off; colormap(gca, hot); colorbar; title('Butterworth n=1');
subplot(2,3,5); imagesc(fftshift(H_bw2)); axis image off; colormap(gca, hot); colorbar; title('Butterworth n=2');
subplot(2,3,6); imagesc(fftshift(H_bw4)); axis image off; colormap(gca, hot); colorbar; title('Butterworth n=4');
sgtitle(sprintf('Low-pass responses (cutoff=%.3f)', cutoff));

out2 = fullfile(results_root, 'lpf_responses.png');
saveas(h2, out2);
fprintf('Saved %s\n', out2);

end

function H = get_filter(img_size, cutoff, type, order)
% Helper: call existing design_filter if present, otherwise compute locally
if nargin < 4, order = 2; end
if exist('design_filter', 'file') == 2
    try
        H = design_filter(img_size, cutoff, type, order);
        return;
    catch
        % fall through to local implementation
    end
end

M = img_size(1); N = img_size(2);
[u, v] = meshgrid(-N/2:N/2-1, -M/2:M/2-1);
D = sqrt(u.^2 + v.^2);
D = D / max(D(:));
switch lower(type)
    case 'ideal'
        H = double(D <= cutoff);
    case 'gaussian'
        sigma = cutoff;
        H = exp(-(D.^2) ./ (2 * sigma^2));
    case 'butterworth'
        H = 1 ./ (1 + (D ./ cutoff).^(2 * order));
    otherwise
        error('Unknown filter type: %s', type);
end
H = fftshift(H);
end
