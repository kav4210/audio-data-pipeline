# Audio Data Pipeline

A small pipeline that creates, augments, and simulates audio data for machine learning experiments, then loads every clip and every quality check into PostgreSQL. I built it to practice the data engineering side of audio ML, where researchers need lots of labeled clips and need to trust them.

## What it does

1. **Create.** Generates labeled synthetic source clips (pure tones, harmonic tones, log chirps, noise bursts) at 16 kHz, 3 seconds each, with the generating parameters stored as metadata.
2. **Simulate.** Builds a synthetic room impulse response for a target RT60 (reverberation time) and convolves it with a clip. The RT60 is then measured back from the impulse response with Schroeder backward integration (T20 method), so every simulated room is checked against what was asked for.
3. **Augment.** Five recipes, four randomly chosen per source clip: added noise at a target SNR, room reverb, pitch shift, gain change, and reverb plus noise.
4. **Check quality.** Every augmented clip is written to a 16-bit WAV, read back, and checked as the file that would actually ship. Checks are finite values, exact length, not silent, clipped fraction at most 1%, SNR within 0.5 dB of target (for noise recipes), and RT60 within 15% of target (for reverb recipes).
5. **Load.** Source clips, augmented clips, and one row per quality check go into PostgreSQL with SHA-256 hashes, so any clip is traceable to its recipe and parameters.

## Results (seed 7, 500 source clips, 4 variants each)

| | |
|---|---|
| Source clips | 500 |
| Augmented clips | 2,000 |
| Quality checks recorded | 9,618 |
| Passed all checks | 1,846 (92.3%) |
| Failed | 154, all on the clipping check |
| Runtime | about 9 seconds |

| Recipe | Clips | Pass % |
|---|---|---|
| pitch | 391 | 100.0 |
| reverb | 403 | 100.0 |
| reverb_noise | 413 | 95.2 |
| noise | 389 | 86.4 |
| gain | 404 | 80.0 |

Every failure was clipping, caused by gain changes of +12 dB and by low-SNR noise pushing a peak past full scale. The gate caught them before they could reach a training set. The SNR check (802 clips) and the RT60 check (816 clips) had no failures. Running the pipeline twice with the same seed produced identical files and identical totals.

## Run it

```bash
pip install -r requirements.txt
createdb audio_pipeline
export DATABASE_URL="dbname=audio_pipeline"
python run_pipeline.py --n 500 --variants 4 --seed 7
pytest
```

Useful queries live in `sql/schema.sql` (the `v_recipe_quality` view), for example failed checks by type:

```sql
SELECT check_name, COUNT(*) FILTER (WHERE NOT passed) AS failed, COUNT(*) AS total
FROM quality_checks GROUP BY check_name ORDER BY check_name;
```

## Tests

14 pytest tests cover the RT60 estimator (recovers the target within 15% across 25 random rooms at four decay times), exact SNR on noise, pitch shift doubling a 440 Hz tone to 880 Hz, headroom on every clip type, the quality gate catching clipping, silence and NaN, and same seed giving byte-identical files.

## Limits

The audio is synthetic, not recorded, and the room model is statistical decaying noise, not a geometric image-source simulation. The point is the pipeline and the checks, not realistic acoustics. I tested it on a local PostgreSQL 16 install and have not containerized it.
