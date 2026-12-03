import os

import psycopg2
from psycopg2.extras import Json

SCHEMA = os.path.join(os.path.dirname(__file__), "..", "sql", "schema.sql")


def connect():
    return psycopg2.connect(os.environ.get("DATABASE_URL", "dbname=audio_pipeline"))


def reset_schema(conn):
    with conn.cursor() as cur, open(SCHEMA) as f:
        cur.execute(f.read())
    conn.commit()


def insert_record(cur, rec):
    s = rec["source"]
    cur.execute(
        "INSERT INTO source_clips (kind, params, sample_rate, n_samples, sha256, path) "
        "VALUES (%s,%s,%s,%s,%s,%s) RETURNING clip_id",
        (s["kind"], Json(s["params"]), s["sample_rate"], s["n_samples"], s["sha256"], s["path"]))
    clip_id = cur.fetchone()[0]
    for a in rec["augmented"]:
        cur.execute(
            "INSERT INTO augmented_clips (clip_id, recipe, params, rms, peak, sha256, path, passed) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING aug_id",
            (clip_id, a["recipe"], Json(a["params"]), a["rms"], a["peak"], a["sha256"], a["path"], a["passed"]))
        aug_id = cur.fetchone()[0]
        for name, value, threshold, passed in a["checks"]:
            cur.execute(
                "INSERT INTO quality_checks (aug_id, check_name, value, threshold, passed) "
                "VALUES (%s,%s,%s,%s,%s)", (aug_id, name, value, threshold, passed))
