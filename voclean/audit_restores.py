"""Cross-check every window that deepfix restored against the original audit.

A restore means "there is no mat in this window". But the audit pass already
heard swear words on the ORIGINAL mix; if a confident hit lies inside a window
that was given back, the restore is a regression and the word is audible again.

  python -m voclean restores
"""
import json
import os
import re

from . import paths

ROOT = paths.MUSIC
WORK = paths.WORK
LOGS = ["deepfix_all.txt", "deepfix_last5.txt", "deepfix_last3.txt",
        "deepfix_siski.txt", "deepfix_truth8.txt", "deepfix_two.txt"]
P_MIN = 0.45


def fix_name(s):
    """Logs were written through a cp866 console, so Cyrillic names arrive as
    UTF-8 bytes decoded as cp866; put them back."""
    try:
        return s.encode("cp866").decode("utf-8")
    except Exception:
        return s


def restores():
    out = []
    for log in LOGS:
        p = os.path.join(WORK, log)
        if not os.path.exists(p):
            continue
        cur = None
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"\[\d+/\d+\] (.+?):\s", line.strip())
            if m:
                cur = fix_name(m.group(1))
                continue
            m = re.match(r"restore ([\d.]+)-([\d.]+)", line.strip())
            if m and cur:
                out.append((cur, float(m.group(1)), float(m.group(2)), log))
    return out


def main():
    hits = {}
    for r in json.load(open(os.path.join(ROOT, "_audit_asr.json"), encoding="utf-8")):
        key = r["file"].replace(" (clean).flac", "")
        hits[key] = r.get("hits", [])
    regs = {}
    try:
        for r in json.load(open(os.path.join(ROOT, "_verify_structure.json"), encoding="utf-8")):
            regs[r["file"].replace(" (clean).flac", "")] = r.get("reg", [])
    except Exception:
        pass

    def exposed(h, rr):
        cov = sum(max(0.0, min(h["b"], y) - max(h["a"], x)) for x, y in rr)
        return (h["b"] - h["a"]) - cov

    bad = []
    for f, a, b, log in restores():
        inside = [h for h in hits.get(f, []) if a <= h["a"] <= b
                  and h.get("p", 0) >= P_MIN and exposed(h, regs.get(f, [])) > 0.12]
        if inside:
            bad.append((f, a, b, log, inside))
    print(f"{len(restores())} restores checked, {len(bad)} suspicious\n")
    for f, a, b, log, inside in bad:
        print(f"{f:40s} {a:7.2f}-{b:7.2f}  ({log})")
        for h in inside:
            print(f"    {h['word']:12s} {h['a']:7.2f}-{h['b']:6.2f} p={h['p']:.2f}  "
                  f"{h.get('ctx', '')[:80]}")
    out = os.path.join(WORK, "_restore_audit.json")
    json.dump([{"file": f, "a": a, "b": b, "log": log, "hits": inside}
               for f, a, b, log, inside in bad],
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
