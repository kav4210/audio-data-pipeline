"""Generate labeled synthetic source clips (the 'create' step)."""
import numpy as np
from scipy.signal import chirp

from . import SR, DUR, N_SAMPLES

KINDS = ["tone", "harmonic", "chirp", "noise_burst"]


def _fade(x, ms=10):
    n = int(SR * ms / 1000)
    ramp = np.linspace(0.0, 1.0, n)
    x = x.copy()
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def make_clip(kind, rng):
    t = np.arange(N_SAMPLES) / SR
    meta = {"kind": kind}
    if kind == "tone":
        f0 = float(rng.uniform(100, 4000))
        x = np.sin(2 * np.pi * f0 * t)
        meta["f0_hz"] = round(f0, 2)
    elif kind == "harmonic":
        f0 = float(rng.uniform(100, 800))
        k = int(rng.integers(3, 8))
        x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, k + 1))
        meta.update(f0_hz=round(f0, 2), harmonics=k)
    elif kind == "chirp":
        f_start = float(rng.uniform(100, 500))
        f_end = float(rng.uniform(1000, 6000))
        x = chirp(t, f0=f_start, t1=DUR, f1=f_end, method="logarithmic")
        meta.update(f_start_hz=round(f_start, 2), f_end_hz=round(f_end, 2))
    elif kind == "noise_burst":
        center = float(rng.uniform(1.0, 2.0))
        width = float(rng.uniform(0.15, 0.5))
        env = np.exp(-0.5 * ((t - center) / width) ** 2)
        x = rng.standard_normal(N_SAMPLES) * env
        meta.update(center_s=round(center, 3), width_s=round(width, 3))
    else:
        raise ValueError(kind)
    x = _fade(x)
    x = x / np.max(np.abs(x)) * 0.5      # peak 0.5 leaves headroom for gain changes
    return x.astype(np.float32), meta
