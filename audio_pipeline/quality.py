"""Quality gate. Every augmented clip gets a row per check; a clip passes only if all checks pass."""
import numpy as np

from . import N_SAMPLES

THRESHOLDS = {
    "min_rms": 1e-3,
    "max_clipped_fraction": 0.01,
    "max_snr_error_db": 0.5,
    "max_rt60_error_pct": 15.0,
}


def snr_db(reference, delivered):
    """SNR of the delivered file against the clean reference it was made from."""
    ref = reference.astype(np.float64)
    resid = delivered.astype(np.float64) - ref
    return float(10 * np.log10(np.mean(ref ** 2) / np.mean(resid ** 2)))


def clipped_fraction(x):
    return float(np.mean(np.abs(x) >= 0.999))


def run_checks(delivered, *, target_snr_db=None, clean_reference=None,
               target_rt60=None, measured_rt60=None):
    rms = float(np.sqrt(np.mean(delivered.astype(np.float64) ** 2)))
    checks = [
        ("finite", float(np.all(np.isfinite(delivered))), 1.0, np.all(np.isfinite(delivered))),
        ("duration_samples", float(len(delivered)), float(N_SAMPLES), len(delivered) == N_SAMPLES),
        ("not_silent_rms", rms, THRESHOLDS["min_rms"], rms >= THRESHOLDS["min_rms"]),
    ]
    cf = clipped_fraction(delivered)
    checks.append(("clipped_fraction", cf, THRESHOLDS["max_clipped_fraction"],
                   cf <= THRESHOLDS["max_clipped_fraction"]))
    if target_snr_db is not None:
        err = abs(snr_db(clean_reference, delivered) - target_snr_db)
        checks.append(("snr_error_db", err, THRESHOLDS["max_snr_error_db"],
                       err <= THRESHOLDS["max_snr_error_db"]))
    if target_rt60 is not None:
        err = abs(measured_rt60 - target_rt60) / target_rt60 * 100
        checks.append(("rt60_error_pct", float(err), THRESHOLDS["max_rt60_error_pct"],
                       bool(err <= THRESHOLDS["max_rt60_error_pct"])))
    return [(n, v, t, bool(p)) for n, v, t, p in checks]
