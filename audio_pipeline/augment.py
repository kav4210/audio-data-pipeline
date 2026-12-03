"""Augmentations (the 'augment' step). Each returns a new array and never edits its input."""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def add_noise_snr(x, snr_db, rng):
    noise = rng.standard_normal(len(x))
    p_x = np.mean(x.astype(np.float64) ** 2)
    p_n = np.mean(noise ** 2)
    noise *= np.sqrt(p_x / (p_n * 10 ** (snr_db / 10)))
    return (x + noise).astype(np.float32)


def pitch_shift(x, semitones):
    """Resampling pitch shift. Changes duration too, so the result is cropped or padded back."""
    ratio = 2 ** (semitones / 12)
    frac = Fraction(1 / ratio).limit_denominator(1000)
    y = resample_poly(x, frac.numerator, frac.denominator)
    if len(y) >= len(x):
        y = y[: len(x)]
    else:
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


def apply_gain(x, gain_db):
    return (x * 10 ** (gain_db / 20)).astype(np.float32)


def hard_clip(x):
    return np.clip(x, -1.0, 1.0).astype(np.float32)
