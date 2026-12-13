"""Recompute the audit coverage against the cuts the files have NOW.

The audit recorded swear words heard on the ORIGINAL mix together with how much
of each word fell outside the cuts of that moment. Cuts have changed since, so
a word that was covered can be audible again after a restore or a narrowing.
This prints every confident audit hit whose audio is no longer fully covered.

  python -m voclean coverage [--p 0.45] [--exp 0.15]
"""
import json
import os
import sys

from . import paths

ROOT = paths.MUSIC
WORK = paths.WORK


def covered(a, b, regs):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in regs)


def main():
    p_min, exp_min = 0.45, 0.15
    for i, a in enumerate(sys.argv[1:]):
        if a == "--p":
            p_min = float(sys.argv[i + 2])
        if a == "--exp":
            exp_min = float(sys.argv[i + 2])
    regs = {r["file"]: r.get("reg", [])
            for r in json.load(open(os.path.join(ROOT, "_verify_structure.json"),
                                    encoding="utf-8"))}
    audit = json.load(open(os.path.join(ROOT, "_audit_asr.json"), encoding="utf-8"))
    rows = []
    for r in audit:
        key = r["file"].replace(" (clean).flac", ".mp3")
        rr = regs.get(r["file"], [])
        for h in r.get("hits", []):
            if h.get("p", 0) < p_min:
                continue
            exp = (h["b"] - h["a"]) - covered(h["a"], h["b"], rr)
            if exp >= exp_min:
                rows.append({"file": key, "word": h["word"], "a": h["a"], "b": h["b"],
                             "p": h["p"], "exposed": round(exp, 2), "ctx": h.get("ctx", "")})
    rows.sort(key=lambda r: (-r["p"], r["file"]))
    print(f"{len(rows)} hit(s) not fully covered (p>={p_min}, exposed>={exp_min})\n")
    for r in rows:
        print(f"{r['file'][:-4]:36s} {r['word']:10s} {r['a']:7.2f}-{r['b']:6.2f} "
              f"p={r['p']:.2f} exp={r['exposed']:.2f}")
        print(f"     {r['ctx'][:110]}")
    out = os.path.join(WORK, "_coverage.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
