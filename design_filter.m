function H = design_filter(img_size, cutoff, type, order)
% Create a low-pass filter frequency response H for a given image size
% img_size: [M, N]
% cutoff: normalized cutoff frequency (0..1)
% type: 'ideal' | 'gaussian' | 'butterworth'
% order: order for Butterworth filter (optional)

% Default Butterworth order if not provided
if nargin < 4
    order = 2;
end

M = img_size(1);
N = img_size(2);

% Create a frequency grid centered at zero (before fftshift)
[u, v] = meshgrid(-N/2:N/2-1, -M/2:M/2-1);

% Radial frequency distance from center for each frequency bin
D = sqrt(u.^2 + v.^2);

% Normalize D to the range [0,1] so cutoff is relative
D = D / max(D(:));

switch lower(type)
    case 'ideal'
        % Ideal low-pass: 1 inside cutoff, 0 outside
        H = double(D <= cutoff);

    case 'gaussian'
        % For convenience, treat cutoff as sigma for the Gaussian
        sigma = cutoff;
        H = exp(-(D.^2) / (2 * sigma^2));

    case 'butterworth'
        % Butterworth low-pass: smooth roll-off controlled by 'order'
        H = 1 ./ (1 + (D ./ cutoff).^(2 * order));

    otherwise
        error('Unknown filter type');
end

% Shift zero-frequency component to center for multiplication with fft2 output
H = fftshift(H);
end