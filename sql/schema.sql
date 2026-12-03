DROP VIEW  IF EXISTS v_recipe_quality;
DROP TABLE IF EXISTS quality_checks;
DROP TABLE IF EXISTS augmented_clips;
DROP TABLE IF EXISTS source_clips;

CREATE TABLE source_clips (
    clip_id      SERIAL PRIMARY KEY,
    kind         TEXT NOT NULL,
    params       JSONB NOT NULL,
    sample_rate  INTEGER NOT NULL,
    n_samples    INTEGER NOT NULL,
    sha256       TEXT NOT NULL UNIQUE,
    path         TEXT NOT NULL
);

CREATE TABLE augmented_clips (
    aug_id       SERIAL PRIMARY KEY,
    clip_id      INTEGER NOT NULL REFERENCES source_clips(clip_id),
    recipe       TEXT NOT NULL,
    params       JSONB NOT NULL,
    rms          DOUBLE PRECISION NOT NULL,
    peak         DOUBLE PRECISION NOT NULL,
    sha256       TEXT NOT NULL UNIQUE,
    path         TEXT NOT NULL,
    passed       BOOLEAN NOT NULL
);

CREATE TABLE quality_checks (
    check_id     SERIAL PRIMARY KEY,
    aug_id       INTEGER NOT NULL REFERENCES augmented_clips(aug_id),
    check_name   TEXT NOT NULL,
    value        DOUBLE PRECISION NOT NULL,
    threshold    DOUBLE PRECISION NOT NULL,
    passed       BOOLEAN NOT NULL
);

CREATE INDEX ON augmented_clips (clip_id);
CREATE INDEX ON quality_checks (aug_id);

CREATE VIEW v_recipe_quality AS
SELECT recipe,
       COUNT(*)                                              AS clips,
       COUNT(*) FILTER (WHERE passed)                        AS passed,
       ROUND(100.0 * COUNT(*) FILTER (WHERE passed) / COUNT(*), 1) AS pass_pct
FROM augmented_clips
GROUP BY recipe
ORDER BY recipe;
