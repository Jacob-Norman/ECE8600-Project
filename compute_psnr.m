function psnr_val = compute_psnr(img, ref)
% Compute Peak Signal-to-Noise Ratio (PSNR) between img and reference.
% Supports grayscale (2D) or RGB (MxNx3). For RGB, compute PSNR per channel
% and return the average PSNR across the three channels.
% Inputs are assumed in range [0,1]; PSNR in decibels (dB).

if ndims(img) == 3 && size(img,3) == 3
    psnr_ch = zeros(1,3);
    for ch = 1:3
        diff = img(:,:,ch) - ref(:,:,ch);
        mse = mean(diff(:).^2);
        if mse == 0
            psnr_ch(ch) = Inf;
        else
            psnr_ch(ch) = 10 * log10(1 / mse);
        end
    end
    % Return the average of the three channel PSNR values
    psnr_val = mean(psnr_ch);
else
    % Grayscale or single-channel
    mse = mean((img(:) - ref(:)).^2);
    if mse == 0
        psnr_val = Inf;
    else
        psnr_val = 10 * log10(1 / mse);
    end
end
end