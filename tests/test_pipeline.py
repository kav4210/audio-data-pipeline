import numpy as np
import pytest

from audio_pipeline import N_SAMPLES, SR
from audio_pipeline.augment import add_noise_snr, apply_gain, hard_clip, pitch_shift
from audio_pipeline.pipeline import build_dataset
from audio_pipeline.quality import run_checks, snr_db
from audio_pipeline.room import measure_rt60, synth_rir
from audio_pipeline.synth import KINDS, make_clip


@pytest.mark.parametrize("rt60", [0.2, 0.5, 0.8, 1.2])
def test_rt60_estimator_recovers_target(rt60):
    errs = []
    for seed in range(25):
        h = synth_rir(rt60, SR, np.random.default_rng(seed))
        errs.append(abs(measure_rt60(h, SR) - rt60) / rt60)
    assert max(errs) < 0.15


@pytest.mark.parametrize("snr", [0, 5, 10, 20])
def test_noise_hits_requested_snr(snr):
    rng = np.random.default_rng(1)
    x, _ = make_clip("harmonic", rng)
    y = add_noise_snr(x, snr, rng)
    assert abs(snr_db(x, y) - snr) < 0.05


def test_pitch_shift_up_one_octave_doubles_frequency():
    t = np.arange(N_SAMPLES) / SR
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = pitch_shift(x, 12)
    peak_hz = np.argmax(np.abs(np.fft.rfft(y[: SR]))) * SR / SR
    assert abs(peak_hz - 880) < 5


def test_every_kind_has_headroom_and_right_length():
    for kind in KINDS:
        x, _ = make_clip(kind, np.random.default_rng(0))
        assert len(x) == N_SAMPLES and np.max(np.abs(x)) == pytest.approx(0.5, abs=1e-6)


def test_quality_gate_flags_clipping():
    x, _ = make_clip("tone", np.random.default_rng(0))
    loud = hard_clip(apply_gain(x, 12))
    results = {n: p for n, _, _, p in run_checks(loud)}
    assert results["clipped_fraction"] is False
    assert results["finite"] and results["duration_samples"]


def test_quality_gate_flags_silence_and_nan():
    silent = np.zeros(N_SAMPLES, dtype=np.float32)
    assert {n: p for n, _, _, p in run_checks(silent)}["not_silent_rms"] is False
    bad = silent.copy(); bad[10] = np.nan
    assert {n: p for n, _, _, p in run_checks(bad)}["finite"] is False


def test_same_seed_gives_identical_files(tmp_path):
    a = [(r["source"]["sha256"], [v["sha256"] for v in r["augmented"]])
         for r in build_dataset(8, 4, 7, str(tmp_path / "a"))]
    b = [(r["source"]["sha256"], [v["sha256"] for v in r["augmented"]])
         for r in build_dataset(8, 4, 7, str(tmp_path / "b"))]
    assert a == b


def test_different_seed_changes_files(tmp_path):
    a = next(build_dataset(1, 4, 7, str(tmp_path / "a")))["source"]["sha256"]
    b = next(build_dataset(1, 4, 8, str(tmp_path / "b")))["source"]["sha256"]
    assert a != b
