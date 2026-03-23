function output = apply_filter_fft(input, H)
% Apply a frequency-domain filter to an image using transfer function H
% Supports grayscale (2D) or RGB (M x N x 3) images by filtering each
% channel independently and recombining.
%
% input: spatial-domain image (2D or 3D)
% H: frequency-domain filter (2D, same spatial size as fft2(input(:,:,1)))
% output: filtered image in spatial domain (same size as input)

% If RGB, filter each channel separately
if ndims(input) == 3 && size(input,3) == 3
	output = zeros(size(input));
	for ch = 1:3
		% 2D FFT of single channel
		F = fft2(input(:,:,ch));
		% Apply filter in frequency domain
		G = H .* F;
		% Inverse FFT and keep real part
		output(:,:,ch) = real(ifft2(G));
	end
else
	% Grayscale case
	F = fft2(input);
	G = H .* F;
	output = real(ifft2(G));
end
end