"""Build the dataset. Everything is seeded, so the same seed always yields the same files."""
import hashlib
import io
import json
import os

import numpy as np
import soundfile as sf

from . import SR, N_SAMPLES
from .augment import add_noise_snr, apply_gain, hard_clip, pitch_shift
from .quality import run_checks
from .room import apply_room, measure_rt60, synth_rir
from .synth import KINDS, make_clip

RECIPES = ["noise", "reverb", "pitch", "gain", "reverb_noise"]
SNR_CHOICES = [0, 5, 10, 20]
SEMITONES = [-4, -2, 2, 4]
GAINS_DB = [-12, -6, 6, 12]


def to_wav_bytes(x):
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _digest(b):
    return hashlib.sha256(b).hexdigest()


def make_variant(recipe, x, rng):
    """Return (audio, params, qc_kwargs). qc_kwargs tells the quality gate what to verify."""
    params, qc = {"recipe": recipe}, {}
    if recipe == "noise":
        snr = int(rng.choice(SNR_CHOICES))
        y = hard_clip(add_noise_snr(x, snr, rng))
        params["snr_db"] = snr
        qc = dict(target_snr_db=snr, clean_reference=x)
    elif recipe == "reverb":
        rt60 = round(float(rng.uniform(0.2, 1.2)), 3)
        h = synth_rir(rt60, SR, rng)
        y = apply_room(x, h)
        params["rt60_target_s"] = rt60
        qc = dict(target_rt60=rt60, measured_rt60=measure_rt60(h, SR))
        params["rt60_measured_s"] = round(qc["measured_rt60"], 3)
    elif recipe == "pitch":
        semi = int(rng.choice(SEMITONES))
        y = pitch_shift(x, semi)
        params["semitones"] = semi
    elif recipe == "gain":
        g = int(rng.choice(GAINS_DB))
        y = hard_clip(apply_gain(x, g))
        params["gain_db"] = g
    elif recipe == "reverb_noise":
        rt60 = round(float(rng.uniform(0.2, 1.2)), 3)
        snr = int(rng.choice(SNR_CHOICES))
        h = synth_rir(rt60, SR, rng)
        wet = apply_room(x, h)
        y = hard_clip(add_noise_snr(wet, snr, rng))
        params.update(rt60_target_s=rt60, snr_db=snr)
        qc = dict(target_rt60=rt60, measured_rt60=measure_rt60(h, SR),
                  target_snr_db=snr, clean_reference=wet)
        params["rt60_measured_s"] = round(qc["measured_rt60"], 3)
    else:
        raise ValueError(recipe)
    return y.astype(np.float32), params, qc


def build_dataset(n_sources, variants, seed, out_dir):
    """Yield one dict per source clip with its augmented variants and quality results."""
    os.makedirs(os.path.join(out_dir, "source"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "augmented"), exist_ok=True)
    for i in range(n_sources):
        rng = np.random.default_rng([seed, i])
        kind = KINDS[i % len(KINDS)]
        x, meta = make_clip(kind, rng)
        src_bytes = to_wav_bytes(x)
        src_path = os.path.join(out_dir, "source", f"src_{i:05d}.wav")
        with open(src_path, "wb") as f:
            f.write(src_bytes)
        record = {"source": dict(kind=kind, params=meta, sample_rate=SR, n_samples=N_SAMPLES,
                                 sha256=_digest(src_bytes), path=src_path), "augmented": []}
        recipes = rng.choice(RECIPES, size=variants, replace=False)
        for j, recipe in enumerate(recipes):
            y, params, qc = make_variant(str(recipe), x, rng)
            wav = to_wav_bytes(y)
            path = os.path.join(out_dir, "augmented", f"aug_{i:05d}_{j}.wav")
            with open(path, "wb") as f:
                f.write(wav)
            delivered, _ = sf.read(io.BytesIO(wav), dtype="float32")   # check the file we actually ship
            checks = run_checks(delivered, **qc)
            record["augmented"].append(dict(
                recipe=str(recipe), params=params,
                rms=float(np.sqrt(np.mean(delivered.astype(np.float64) ** 2))),
                peak=float(np.max(np.abs(delivered))), sha256=_digest(wav), path=path,
                passed=all(c[3] for c in checks), checks=checks))
        yield record
