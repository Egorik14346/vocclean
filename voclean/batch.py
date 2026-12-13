"""Batch: clean every track in a folder, report at the end."""
import argparse
import csv
import os
import time
import traceback

from . import clean_track as CT

EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aiff", ".aif", ".opus", ".ogg"}


def collect(root, skip_existing=True, fmt="flac"):
    out = []
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ("_clean_check", "tmp")]
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in EXTS:
                continue
            stem = os.path.splitext(fn)[0]
            if stem.endswith("(clean)"):
                continue
            p = os.path.join(dirpath, fn)
            dst = os.path.join(dirpath, f"{stem} (clean).{fmt}")
            if skip_existing and os.path.exists(dst):
                continue
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--format", choices=["wav", "flac", "mp3"], default="flac")
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    files = collect(args.root, fmt=args.format)
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} tracks to process")
    if args.dry:
        for f in files:
            print("  ", os.path.basename(f))
        return

    all_rows, failed = [], []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        print(f"\n=== [{i}/{len(files)}] {os.path.basename(p)}", flush=True)
        try:
            rows, _ = CT.clean(p, os.path.dirname(p), args.format, args.soft)
            all_rows.extend(rows)
        except Exception as e:
            print("FAILED:", type(e).__name__, e, flush=True)
            traceback.print_exc()
            failed.append((p, f"{type(e).__name__}: {e}"))
        # write report after every track so nothing is lost
        report = args.report or os.path.join(args.root, "_clean_report.csv")
        with open(report, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in all_rows for k in r}))
            w.writeheader()
            w.writerows(all_rows)
        el = time.time() - t0
        eta = el / i * (len(files) - i)
        print(f"    elapsed {el/60:.0f} min, eta {eta/60:.0f} min", flush=True)

    print(f"\ndone: {len(files)-len(failed)} ok, {len(failed)} failed in "
          f"{(time.time()-t0)/60:.0f} min")
    for p, e in failed:
        print("  FAIL", os.path.basename(p), e)


if __name__ == "__main__":
    main()
