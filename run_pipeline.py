"""python run_pipeline.py --n 500 --variants 4 --seed 7"""
import argparse
import time

from audio_pipeline import db
from audio_pipeline.pipeline import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="source clips")
    ap.add_argument("--variants", type=int, default=4, help="augmented variants per source clip")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    t0 = time.time()
    conn = db.connect()
    db.reset_schema(conn)
    with conn.cursor() as cur:
        for rec in build_dataset(args.n, args.variants, args.seed, args.out):
            db.insert_record(cur, rec)
    conn.commit()
    secs = time.time() - t0

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM source_clips"); n_src = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE passed) FROM augmented_clips")
        n_aug, n_ok = cur.fetchone()
        cur.execute("SELECT COUNT(*) FROM quality_checks"); n_chk = cur.fetchone()[0]
        cur.execute("SELECT * FROM v_recipe_quality"); by_recipe = cur.fetchall()
        cur.execute("SELECT check_name, COUNT(*) FROM quality_checks WHERE NOT passed "
                    "GROUP BY check_name ORDER BY 2 DESC"); fails = cur.fetchall()
    print(f"source clips: {n_src}\naugmented clips: {n_aug}\nquality checks recorded: {n_chk}")
    print(f"passed: {n_ok} ({100*n_ok/n_aug:.1f}%)   failed: {n_aug-n_ok}")
    print("\nrecipe            clips  passed  pass%")
    for r, c, p, pct in by_recipe:
        print(f"{r:<16} {c:>6} {p:>7} {pct:>6}")
    print("\nfailed checks:", fails or "none")
    print(f"\nruntime: {secs:.1f}s")


if __name__ == "__main__":
    main()
