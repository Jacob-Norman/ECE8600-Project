function [noisy, ref] = load_dataset(base_path, batch_num)
% Load a noisy/reference image pair for a given batch number
% Returns images in their original color format (RGB) as doubles in [0,1].

% Construct folder and image base names using zero-padded indices
batch_str = sprintf('Batch_%03d', batch_num);
img_str   = sprintf('IMG_%03d', batch_num);

% Full paths to the noisy and reference images
noisy_path = fullfile(base_path, batch_str, [img_str '_noisy.bmp']);
ref_path   = fullfile(base_path, batch_str, [img_str '_ref.bmp']);

% Read images and convert to double in range [0,1]. Keep color.
noisy = im2double(imread(noisy_path));
ref   = im2double(imread(ref_path));
end