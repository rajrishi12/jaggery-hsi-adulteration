"""
Step 2 - Preprocessing
  1. Noisy-band removal   : drop the first / last bands (sensor noise)
  2. Pixel cleaning       : erode block edges, remove glare pixels
  3. Smoothing            : Savitzky-Golay filter along the spectrum
  4. Normalization        : SNV (Standard Normal Variate) per pixel
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.signal import savgol_filter

from config import (EDGE_EROSION, GLARE_PERCENTILE, SG_ORDER, SG_WINDOW,
                    TRIM_BANDS)


def remove_noisy_bands(cube, wl, trim=TRIM_BANDS):
    """Drop the noisy first/last bands: 204 -> 194 bands (~410-990 nm)."""
    lo, hi = trim
    return cube[:, :, lo:cube.shape[2] - hi], wl[lo:len(wl) - hi]


def clean_block_mask(mask, img, min_pixels=1):
    """Remove edge pixels (mixed with background) and glare pixels
    (top 1 % brightest) from one block mask.
    Returns None if fewer than min_pixels remain after edge removal."""
    mask = binary_erosion(mask, iterations=EDGE_EROSION)
    if mask.sum() < min_pixels:
        return None
    return mask & (img < np.percentile(img[mask], GLARE_PERCENTILE))


def savgol_smooth(X):
    """Savitzky-Golay smoothing of each spectrum (rows of X)."""
    return savgol_filter(X, window_length=SG_WINDOW, polyorder=SG_ORDER,
                         axis=1)


def snv(X):
    """Standard Normal Variate: each spectrum -> mean 0, std 1.
    Removes brightness / scattering differences between pixels."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    return (X - mu) / sd


def preprocess(X):
    """Full spectral preprocessing used for every model:
    Savitzky-Golay smoothing + SNV normalization."""
    return snv(savgol_smooth(X))
