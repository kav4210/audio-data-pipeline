"""Room acoustics simulation (the 'simulate' step).

A synthetic room impulse response (RIR) is exponentially decaying noise whose decay
rate is set by the target RT60. RT60 is then measured back from the RIR with Schroeder
backward integration (T20 method, fit from -5 dB to -25 dB), so every simulated room
can be checked against what was asked for.
"""
import numpy as np
from scipy.signal import fftconvolve


def synth_rir(rt60, sr, rng):
    length = int(sr * rt60 * 1.5)
    t = np.arange(length) / sr
    decay = np.exp(-np.log(1000.0) * t / rt60)      # amplitude drops 60 dB at t = rt60
    return rng.standard_normal(length) * decay


def measure_rt60(h, sr):
    energy = np.cumsum((h[::-1]) ** 2)[::-1]
    edc_db = 10 * np.log10(energy / energy[0] + 1e-30)
    i5 = int(np.argmax(edc_db <= -5.0))
    i25 = int(np.argmax(edc_db <= -25.0))
    if i25 <= i5 + 2:
        return float("nan")
    t = np.arange(i5, i25) / sr
    slope, _ = np.polyfit(t, edc_db[i5:i25], 1)      # dB per second (negative)
    return float(-60.0 / slope)


def apply_room(x, h):
    y = fftconvolve(x, h)[: len(x)]
    peak_in = np.max(np.abs(x))
    peak_out = np.max(np.abs(y))
    return (y * (peak_in / peak_out)).astype(np.float32)   # keep the level comparable
