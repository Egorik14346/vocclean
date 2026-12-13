"""Clean one track: find every swear word, replace it with the instrumental
(the word disappears, the beat keeps going), write the result next to the
original, and emit a report + before/after clips.

  python -m voclean clean --path "/music/track.mp3" --outdir "/music/clean"
                        [--format wav|mp3] [--soft] [--keep-stems]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from . import align as AL
from . import asr as ASR
from . import fa as FA
from . import linespot as LS
from . import lyrics as LY
from . import paths
from . import profanity as PF
from .blur import xfade_join

SR = 44100
WORK = paths.WORK
TMP = os.path.join(WORK, "tmp")


def log(*a):
    print(*a, flush=True)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_format", path], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    tags = {}
    try:
        tags = {k.lower(): v for k, v in (json.loads(out.stdout)["format"].get("tags") or {}).items()}
    except Exception:
        pass
    return tags


def decode(path, dst):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
                    "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", dst], check=True)


def separate(wav, outdir):
    """demucs (cuda when available); returns (vocals, instrumental) paths"""
    device = os.environ.get("DEMUCS_DEVICE")
    if not device:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    subprocess.run([sys.executable, "-m", "demucs.separate", "--two-stems=vocals",
                    "-n", "htdemucs", "--device", device, "-o", outdir, wav],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    name = os.path.splitext(os.path.basename(wav))[0]
    base = os.path.join(outdir, "htdemucs", name)
    return os.path.join(base, "vocals.wav"), os.path.join(base, "no_vocals.wav")


def envelope_db(mono, hop=441):
    n = len(mono) // hop
    e = np.array([np.sqrt(np.mean(mono[i * hop:(i + 1) * hop] ** 2) + 1e-20) for i in range(n)])
    return 20 * np.log10(e + 1e-12), hop


def refine(voc_mono, s, e, pad=0.05, search=0.14):
    """snap the window to nearby energy dips so we neither clip the word nor cut a neighbour"""
    env, hop = envelope_db(voc_mono)

    def t(i):
        return i * hop / SR

    def rms_between(a, b):
        i0, i1 = max(0, int(a * SR / hop)), min(len(env), int(b * SR / hop) + 1)
        if i1 <= i0:
            return -60.0
        lin = 10 ** (env[i0:i1] / 20)
        return 20 * np.log10(np.sqrt(np.mean(lin ** 2)) + 1e-12)

    target = rms_between(s, e)
    thr = max(target - 12.0, -55.0)

    i = int(s * SR / hop)
    j = max(0, i - int(search * SR / hop))
    ns = s
    for k in range(i, j, -1):
        if env[k] < thr:
            ns = max(0.0, t(k) - 0.012)
            break
    i = int(e * SR / hop)
    j = min(len(env) - 1, i + int(search * SR / hop))
    ne = e
    for k in range(i, j):
        if env[k] < thr:
            ne = t(k) + 0.012
            break
    ns = min(ns, s - 0.008)
    ne = max(ne, e + 0.008)
    return max(0.0, ns - pad), ne + pad


def render(mix, inst, windows):
    out = mix.copy()
    for s, e in windows:
        a, b = max(0, int(s * SR)), min(len(out), int(e * SR))
        if b - a < 32:
            continue
        tmp = out.copy()
        tmp[a:b] = inst[a:b]
        out = xfade_join(out, tmp, a, b, int(0.008 * SR))
    return out


def to_file(arr, dst, fmt, tags):
    tmp = os.path.join(TMP, "_render.wav")
    sf.write(tmp, np.clip(arr, -1, 1), SR, subtype="FLOAT")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", tmp]
    if fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", "320k"]
    elif fmt == "flac":
        cmd += ["-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "8"]
    else:
        cmd += ["-c:a", "pcm_s16le"]
    for k, v in tags.items():
        if v:
            cmd += ["-metadata", f"{k}={v}"]
    cmd.append(dst)
    subprocess.run(cmd, check=True)


def clips(mix, out, windows, tag, outdir):
    """3 s before/after per window, for quick listening"""
    made = []
    for i, (s, e) in enumerate(windows):
        a = max(0.0, s - 1.4)
        b = min(len(mix) / SR, e + 1.6)
        aa, bb = int(a * SR), int(b * SR)
        p = os.path.join(outdir, f"{tag}_{i+1:02d}.wav")
        seg = np.concatenate([mix[aa:bb], np.zeros((int(0.35 * SR), 2)), out[aa:bb]])
        sf.write(p, np.clip(seg, -1, 1), SR, subtype="PCM_24")
        made.append(p)
    return made


def qa_windows(mix, out, windows, model="small"):
    """objective check: transcribe 2.5 s around each window, before vs after"""
    rows = []
    for i, (s, e) in enumerate(windows):
        a = max(0.0, s - 0.9)
        b = min(len(mix) / SR, e + 0.9)
        aa, bb = int(a * SR), int(b * SR)
        for tag, arr in (("before", mix), ("after", out)):
            mono = arr[aa:bb].mean(axis=1)
            from scipy.signal import resample_poly
            audio = resample_poly(mono.astype(np.float32), 160, 441).astype(np.float32)
            words = ASR.transcribe(audio, model=model, beam=1, vad=True)
            txt = " ".join(w["w"] for w in words)
            hits = [w["w"] for w in words if PF.classify(w["w"])]
            rows.append({"n": i + 1, "when": tag, "hits": len(hits),
                         "words": " ".join(hits), "text": txt})
    return rows


def _rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def find_swears_fa(text, audio, soft=False):
    """lyric lines -> acoustic verification -> windows

    Every line that contains a swear word is scored against the model. If the
    score is in line with the other repeats of the same line, the word is cut
    precisely. If the sound does not back the text (edit differs from the lyric
    sheet), the whole line is cut and flagged for review.
    """
    device = os.environ.get("FA_DEVICE", "cpu")
    toks, lines = [], []
    for ln in text.splitlines():
        lt = AL.lyr_tokens(ln)
        if not lt:
            continue
        a = len(toks)
        toks.extend(lt)
        lines.append((a, len(toks), [t[0] for t in lt]))
    if not toks:
        return [], 0.0

    words = [t[0] for t in toks]
    times, logp, fps, vocab, blank = FA.align_ctx(audio, words, device)
    missing = sum(1 for t in times if t is None)
    times = FA.fill_gaps(times)

    levels = [_rms_db(audio[int(t[0] * 16000):int(t[1] * 16000)])
              for t in times if t and t[1] > t[0]]
    med = float(np.median(levels)) if levels else -120.0
    coverage = float(np.mean([lv > med - 18 for lv in levels])) if levels else 0.0
    log(f"      aligned {len(toks)} lyric words, {missing} unplaced, "
        f"speech coverage {coverage*100:.0f}%")
    if coverage < 0.6:
        log("      WARNING: lyrics may not match this song")

    dur = len(audio) / 16000.0

    def swear_idx(a, b):
        return [(i, raw) for i, (raw, _) in enumerate(toks[a:b])
                if (sev := PF.classify(raw)) and (sev == "hard" or soft)]

    # 1. all lines with swears, and the claimed span of each
    groups = {}
    for a, b, lw in lines:
        if not swear_idx(a, b):
            continue
        ts = [t for t in times[a:b] if t]
        if not ts:
            continue
        c0, c1 = min(t[0] for t in ts), max(t[1] for t in ts)
        key = " ".join(w.lower().replace("ё", "е") for w in lw)
        groups.setdefault(key, []).append(
            {"a": a, "b": b, "lw": lw, "c0": c0, "c1": c1})

    # 2. acoustic score of the best placement near each claim
    occ = []
    for key, items in groups.items():
        lw = items[0]["lw"]
        ids_line, _ = LS.ids_for(lw, vocab, blank)
        if not ids_line:
            continue
        best = -1e30
        for it in items:
            w = (it["c1"] - it["c0"]) + 0.5
            it["want"] = w
            it["score"], it["center"] = LS.scan(
                logp, ids_line, it["c0"] - 4.5, it["c1"] + 4.5,
                win_s=w, hop_s=0.1, fps=fps)
            best = max(best, it["score"])
        thr = best - 18.0

        for it in items:
            sw = swear_idx(it["a"], it["b"])
            claim_c = (it["c0"] + it["c1"]) / 2
            near = (it["center"] is not None
                    and abs(it["center"] - claim_c) <= 2.5)
            # repeated lines: require the sound to back this exact repeat;
            # one-off lines: a nearby acoustic match is enough
            ok = near and (len(items) == 1 or it["score"] >= thr)
            log(f"      line {key[:26]!r} score {it['score']:.0f} "
                f"(best {best:.0f}) centre {it['center']} claim {claim_c:.1f} -> "
                f"{'OK' if ok else 'REVIEW'}")
            if ok:
                half = it["want"] / 2 + 0.9
                spans = LS.path_spans(logp, it["lw"], vocab,
                                      it["center"] - half, it["center"] + half,
                                      fps=fps)
                for i, raw in sw:
                    base = spans[i] if i < len(spans) else None
                    ids_w = FA._char_ids(raw, vocab, blank)
                    t = base
                    if ids_w:
                        # fine-tune inside the line, never jump to another word
                        lo = (base[0] - 1.2) if base else it["c0"] - 1.0
                        hi = (base[1] + 1.2) if base else it["c1"] + 1.0
                        _sc, ctr = LS.scan(logp, ids_w, lo, hi,
                                           win_s=0.7, hop_s=0.1, fps=fps)
                        if ctr is not None and base and abs(
                                ctr - (base[0] + base[1]) / 2) <= 1.2:
                            wp = LS.path_spans(logp, [raw], vocab,
                                               ctr - 0.45, ctr + 0.45, fps=fps)
                            if wp and wp[0]:
                                t = wp[0]
                    if not t:
                        t = times[it["a"] + i]
                    if not t:
                        continue
                    occ.append({"word": raw, "severity": "hard",
                                "start": round(t[0], 3), "end": round(t[1], 3),
                                "conf": 0.95, "status": "ok"})
            else:
                raw = " ".join(w for _, w in sw)
                s = max(0.0, it["c0"] - 0.6)
                e = min(dur, it["c1"] + 0.6)
                if e - s > 5.0:
                    mid = (s + e) / 2
                    s, e = mid - 2.5, mid + 2.5
                log(f"      line not confirmed by sound -> cut {s:.2f}-{e:.2f} "
                    f"({raw})")
                occ.append({"word": raw, "severity": "hard",
                            "start": round(s, 3), "end": round(e, 3),
                            "conf": 0.5, "status": "review"})
    return occ, round(coverage, 2)


def clean(path, outdir, fmt="flac", soft=False, keep_stems=False):
    t0 = time.time()
    stem = os.path.splitext(os.path.basename(path))[0]
    tags = probe(path)
    artist = tags.get("artist", "")
    title = tags.get("title", "") or stem
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    wav = os.path.join(TMP, "src.wav")
    decode(path, wav)

    log(f"[1/6] separate: {os.path.basename(path)}")
    FA.unload()
    voc_p, inst_p = separate(wav, os.path.join(TMP, "stems"))
    voc, _ = sf.read(voc_p, always_2d=True, dtype="float64")
    inst, _ = sf.read(inst_p, always_2d=True, dtype="float64")
    mix, _ = sf.read(wav, always_2d=True, dtype="float64")
    n = min(len(mix), len(voc), len(inst))
    mix, voc, inst = mix[:n], voc[:n], inst[:n]

    log("[2/6] lyrics")
    text = LY.get(artist, title)
    source = "lyrics"
    if not text:
        log("      no lyrics -> ASR text only (lower confidence)")

    log("[3/6] align lyrics to audio")
    voc16 = ASR.load16k(voc_p)
    occ = []
    cov = None
    if text:
        occ, cov = find_swears_fa(text, voc16, soft=soft)
    else:
        source = "asr"
        words = ASR.transcribe(voc16, model="small",
                               device=os.environ.get("ASR_DEVICE", "cpu"),
                               compute_type=os.environ.get("ASR_COMPUTE", "int8"),
                               beam=1, vad=True)
        occ = [{"word": w["w"], "severity": "hard", "start": w["s"], "end": w["e"], "conf": 0.4}
               for w in words if PF.classify(w["w"]) or PF.fuzzy(w["w"])]

    if text and os.environ.get("ASR_SWEEP", "0") == "1":
        # ad-lib swears are often absent from the lyric sheet; catch them too
        words = ASR.transcribe(voc16, model=os.environ.get("ASR_SWEEP_MODEL", "base"),
                               device=os.environ.get("ASR_DEVICE", "cpu"),
                               compute_type=os.environ.get("ASR_COMPUTE", "int8"),
                               beam=1, vad=True)
        for w in words:
            hit = PF.classify(w["w"]) or PF.fuzzy(w["w"])
            if not hit or w.get("p", 0) < 0.5:
                continue
            if any(abs(w["s"] - o["start"]) < 0.8 for o in occ):
                continue
            occ.append({"word": w["w"], "severity": "hard", "conf": 0.5,
                        "status": "asr", "start": round(w["s"], 3),
                        "end": round(w["e"], 3)})
        log(f"      ASR sweep: {len(words)} words, {sum(1 for o in occ if o.get('status')=='asr')} extra swears")

    windows = []
    for o in occ:
        s, e = refine(voc.mean(axis=1), o["start"], o["end"])
        o["s_ref"], o["e_ref"] = round(s, 3), round(e, 3)
        windows.append((s, e))
    # merge overlapping
    windows.sort()
    merged = []
    for s, e in windows:
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    windows = merged

    log(f"[4/6] windows: {len(windows)}")
    out = render(mix, inst, windows)

    log("[5/6] write")
    suf = " (clean)"
    ext = {"wav": "wav", "flac": "flac", "mp3": "mp3"}[fmt]
    dst_name = f"{stem}{suf}.{ext}"
    dst = os.path.join(outdir, dst_name)
    newtags = dict(tags)
    newtags["title"] = f"{title}{suf}"
    to_file(out, dst, fmt, newtags)

    log("[6/6] clips")
    clipdir = os.path.join(outdir, "_clean_check", stem)
    os.makedirs(clipdir, exist_ok=True)
    clips(mix, out, windows, "chk", clipdir)

    qa = []
    if os.environ.get("QA", "1") == "1":
        log("[qa] re-listening to every cut")
        qa = qa_windows(mix, out, windows)
        for r in qa:
            flag = "!" if (r["when"] == "after" and r["hits"]) else " "
            log(f"   {flag} #{r['n']:02d} {r['when']:6s} hits={r['hits']:2d} {r['words']}")

    qa_by = {(r["n"], r["when"]): r for r in qa}

    rows = [{"file": os.path.basename(path), "artist": artist, "title": title,
             "lyrics_source": source, "words_found": len(occ), "windows": len(windows),
             "coverage": cov, "output": os.path.basename(dst)}]
    for i, o in enumerate(occ):
        rows.append({"file": os.path.basename(path), "artist": artist, "title": title,
                     "lyrics_source": source, "n": i + 1, "word": o["word"],
                     "start": o["start"], "end": o["end"],
                     "cut_from": o.get("s_ref"), "cut_to": o.get("e_ref"),
                     "conf": o["conf"], "status": o.get("status", "")})
    for i, (s, e) in enumerate(windows):
        b = qa_by.get((i + 1, "before"), {})
        a_ = qa_by.get((i + 1, "after"), {})
        rows.append({"file": os.path.basename(path), "artist": artist, "title": title,
                     "lyrics_source": "qa", "n": i + 1,
                     "start": round(s, 3), "end": round(e, 3),
                     "cut_from": b.get("hits"), "cut_to": a_.get("hits"),
                     "conf": "OK" if not a_.get("hits") else "CHECK",
                     "word": (b.get("words") or "") + " -> " + (a_.get("words") or "")})
    if not keep_stems:
        shutil.rmtree(os.path.join(TMP, "stems"), ignore_errors=True)
    log(f"done in {time.time()-t0:.0f}s -> {dst}")
    return rows, dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--format", choices=["wav", "flac", "mp3"], default="flac")
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--keep-stems", action="store_true")
    args = ap.parse_args()
    outdir = args.outdir or os.path.dirname(args.path)
    rows, dst = clean(args.path, outdir, args.format, args.soft, args.keep_stems)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
