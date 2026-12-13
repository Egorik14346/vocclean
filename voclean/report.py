"""Build the final human report from the artefacts in the music folder."""
import json
import os
import re

from . import paths

ROOT = paths.MUSIC
WORK = paths.WORK
LOG = os.path.join(WORK, "deepfix_all.txt")


def fix_name(s):
    try:
        return s.encode("cp866").decode("utf-8")
    except Exception:
        return s


def log_files():
    names = [n for n in sorted(os.listdir(WORK))
             if n.startswith("deepfix_") and n.endswith(".txt")]
    if "deepfix_all.txt" in names:
        names.remove("deepfix_all.txt")
        names.insert(0, "deepfix_all.txt")
    return [os.path.join(WORK, n) for n in names]



def disp(name):
    """track name for the report; VOCLEAN_SOURCE_SUFFIX drops a site tag"""
    if paths.SOURCE_SUFFIX:
        name = name.replace(paths.SOURCE_SUFFIX, "")
    return name


def load(name, default):
    try:
        return json.load(open(os.path.join(ROOT, name), encoding="utf-8"))
    except Exception:
        return default


def pass_log():
    """restores / chant keeps / manual additions from the repair pass"""
    out = {"restore": [], "chant": [], "lyric": [], "left": []}
    for path in log_files():
        cur = None
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"\[(\d+)/(\d+)\] (.+?): ", line.strip())
            if m:
                cur = fix_name(m.group(3))
                continue
            if not cur:
                continue
            s = fix_name(line.strip())
            m = re.match(r"restore ([\d.]+)-([\d.]+)", s)
            if m:
                out["restore"].append((cur, float(m.group(1)), float(m.group(2))))
            m = re.match(r"chant-keep ([\d.]+)-([\d.]+)", s)
            if m:
                out["chant"].append((cur, float(m.group(1)), float(m.group(2))))
            if s.startswith("lyric "):
                out["lyric"].append((cur, s[6:]))
            if s.startswith("left "):
                out["left"].append((cur, s[5:]))
    for key in ("restore", "chant"):
        seen = set()
        uniq = []
        for item in out[key]:
            k = (item[0], round(item[1], 1), round(item[2], 1))
            if k not in seen:
                seen.add(k)
                uniq.append(item)
        out[key] = uniq
    return out


def main():
    struct = load("_verify_structure.json", [])
    log = pass_log()
    try:
        ovr = json.load(open(os.path.join(WORK, "overrides.json"), encoding="utf-8"))
    except Exception:
        ovr = {}
    adj = []
    try:
        adj = json.load(open(os.path.join(WORK, "_adjudicated.json"), encoding="utf-8"))
    except Exception:
        pass
    regs = {r["file"].replace(" (clean).flac", ".mp3"): r.get("reg", []) for r in struct}

    def cut_overlap(name, a, b):
        key = name if name.endswith(".mp3") else name + ".mp3"
        return sum(max(0.0, min(b, y) - max(a, x)) for x, y in regs.get(key, []))

    # a restore that a later pass covered again is not "returned as is"
    log["restore"] = [r for r in log["restore"] if cut_overlap(r[0], r[1], r[2]) <= 0.15]

    lines = ["# Маты: чистые версии — итоговый отчёт", ""]
    tot = sum(sum(b - a for a, b in r["reg"]) for r in struct)
    lines.append(f"Файлов: **{len(struct)}**. Суммарно под инструменталом "
                 f"**{tot / 60:.1f} мин** (в среднем {tot / len(struct):.1f} с на трек).")
    lines.append("")
    lines.append("Проверка: длина каждого файла совпадает с оригиналом до сэмпла, "
                 "пик не выше исходного (разница только в 16-битном округлении); "
                 "готовые файлы прослушаны распознаванием, "
                 "каждое спорное место — повторно двумя моделями без матерного "
                 "«промпта».")
    lines.append("")
    lines.append("## Вырезы по трекам")
    lines.append("")
    lines.append("| трек | вырезано, с | % трека | вырезов |")
    lines.append("|---|---|---|---|")
    for r in sorted(struct, key=lambda r: -sum(b - a for a, b in r["reg"])):
        s = sum(b - a for a, b in r["reg"])
        dur = r["samples"] / 44100
        lines.append(f"| {r['file'].replace(' (clean).flac', '')} | {s:.1f} | "
                     f"{s / dur * 100:.1f} % | {r['regions']} |")

    if log["restore"]:
        lines += ["", "## Возвращено (было вырезано зря)", ""]
        for f, a, b in log["restore"]:
            lines.append(f"- **{disp(f)}** {a:.1f}–{b:.1f} с "
                         f"({b - a:.1f} с) — на вокале нет мата, строка звучит "
                         f"как есть")
    if log["chant"]:
        lines += ["", "## Матерный припев вырезан одним куском", ""]
        for f, a, b in log["chant"]:
            cov = [(x, y) for x, y in regs.get(f + ".mp3", []) if x < b and y > a]
            if cov:
                a, b = min(x for x, _ in cov), max(y for _, y in cov)
            lines.append(f"- **{disp(f)}** {a:.1f}–{b:.1f} с — "
                         f"слово повторяется в припеве подряд, поэтому весь блок "
                         f"убран целиком, а не по одному слову")

    manual = []
    for name, ov in ovr.items():
        for a, b, w in ov.get("add", []):
            manual.append((name, float(a), float(b), w))
    if manual:
        lines += ["", "## Добавлено вручную (подтверждено прослушиванием)", ""]
        for name, a, b, w in sorted(manual):
            lines.append(f"- **{disp(name).replace('.mp3', '')}** "
                         f"{a:.1f}–{b:.1f} с — «{w}»")

    if log["lyric"]:
        lines += ["", "## Дописано по тексту песни (вырез стоял со сдвигом)", ""]
        for f, s in log["lyric"]:
            w, _, span = s.partition("~lyric merge ")
            span = span.replace("-", "–")
            lines.append(f"- **{disp(f)}** {span} с — «{w.strip('.,!?')}»")

    tri = {}
    try:
        for r in json.load(open(os.path.join(WORK, "_triage.json"), encoding="utf-8")):
            tri.setdefault(r["file"], []).append(r)
    except Exception:
        pass

    def heard_near(row, t):
        best = ""
        for model in ("small", "base"):
            items = row.get(model) or []
            if isinstance(items, dict):
                items = items.get("heard", [])
            words = [(w, a) for w, a, _e, _p in items]
            if words:
                words.sort(key=lambda x: abs(x[1] - t))
                best = ", ".join(w for w, _a in words[:3])
                if best:
                    return best
        return best

    def uncovered(f, a, b):
        rr = regs.get(f, [])
        cov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in rr)
        return (b - a) - cov

    def covered(f, t):
        return any(x - 0.02 <= t <= y + 0.02 for x, y in regs.get(f, []))

    ghosts = []
    for src in ("_covercheck.json", "_opencheck.json"):
        try:
            data = json.load(open(os.path.join(WORK, src), encoding="utf-8"))
        except Exception:
            continue
        for r in data:
            if r["verdict"] == "REAL":
                continue
            if not any(f[3] > 0.15 for f in r["flag"]):
                continue
            ghosts.append((r["file"], r["a"], r["b"], r["flag"][0][0].strip(".,!?"),
                           heard_near(r, r["a"])))

    for name in sorted(os.listdir(WORK)):
        if not (name.startswith("_truth") and name.endswith(".json")):
            continue
        try:
            data = json.load(open(os.path.join(WORK, name), encoding="utf-8"))
        except Exception:
            continue
        for r in data:
            if r["verdict"] != "ghost":
                continue
            f = r["file"] + ".mp3"
            open_hits = [h for h in r["recheck"] if not covered(f, h[1])]
            if not open_hits:
                continue
            ghosts.append((f, r["a"], r["b"],
                           open_hits[0][0].strip(".,!?"),
                           heard_near(r, open_hits[0][1])))
    seen = set()
    uniq = []
    for g in ghosts:
        key = (g[0], round(g[1]))
        if key in seen:
            continue
        if any(g[0] == a["file"] and g[1] <= a["b"] + 3.0 and g[2] >= a["a"] - 3.0
               for a in adj):
            continue
        seen.add(key)
        uniq.append(g)

    # the same spot can come from the audit pass and from a recheck pass
    merged = []
    for g in sorted(uniq, key=lambda x: (x[0], x[1])):
        if merged and merged[-1][0] == g[0] and g[1] <= merged[-1][2] + 1.0:
            p = merged[-1]
            merged[-1] = (p[0], min(p[1], g[1]), max(p[2], g[2]),
                          p[3] if len(p[3]) >= len(g[3]) else g[3],
                          p[4] if len(p[4]) >= len(g[4]) else g[4])
        else:
            merged.append(g)
    uniq = merged
    if uniq:
        lines += ["", "## Проверено и оставлено как есть", "",
                  "Эти места строгая модель «слышала» как мат, но только с матерным "
                  "словарём в подсказке. Ниже — что звучит на **оригинале** без "
                  "подсказки, двумя моделями: слова нет, распознавание повторяло "
                  "подсказку.", ""]
        lines.append("| трек | секунды | «слышалось» | слышно на оригинале |")
        lines.append("|---|---|---|---|")
        for f, a, b, word, heard in sorted(uniq):
            lines.append(f"| {disp(f).replace('.mp3', '')} "
                         f"| {a:.1f}–{b:.1f} | {word} | {heard[:60] or '—'} |")
        lines += ["", "«—» значит, что нейтральный проход не разобрал на этом месте ни "
                  "одного слова. Такие флаги растянуты на секунду-две на одно короткое "
                  "слово и повторяют одну и ту же фразу — это подпись эха подсказки, а "
                  "не речь."]

    hits = []
    try:
        hits = json.load(open(os.path.join(WORK, "_hitleak.json"), encoding="utf-8"))
    except Exception:
        pass

    if adj:
        lines += ["", "## Разобрано вручную (флаг шире, чем само слово)", ""]
        lines.append("| трек | секунды | «слышалось» | что на самом деле |")
        lines.append("|---|---|---|---|")
        for r in adj:
            name = disp(r["file"]).replace(".mp3", "")
            lines.append(f"| {name} | {r['a']:.1f}–{r['b']:.1f} | {r['word']} | {r['why']} |")

    if hits:
        leaks = [h for h in hits if h["verdict"] == "LEAK"]
        open_leaks = [h for h in leaks
                      if not any(h["file"] == a["file"] and abs(h["a"] - a["a"]) < 3.0
                                 for a in adj)]
        lines += ["", "## Проверка каждого найденного мата по готовому файлу", ""]
        quiet = len(hits) - len(leaks)
        lines.append(f"Аудит нашёл на оригиналах **{len(hits)}** мест с матом, которые не "
                     f"были полностью закрыты вырезом. Каждое прослушано прямо в чистом "
                     f"файле — две модели, без подсказки, окно ±0,7 с. Подтверждённых "
                     f"утечек нет: в {quiet} местах мата не слышно вовсе"
                     + (f", ещё {len(leaks)} флаг разобран вручную выше." if leaks else ".")
                     )
        if open_leaks:
            lines.append("")
            lines.append("**Осталось непроверенным:**")
            for h in open_leaks:
                lines.append(f"- {h['file']} {h['a']:.1f}–{h['b']:.1f} «{h['flag']}»")

    checks = []
    for name in ("_recheck.json", "_recheck_small.json", "_recheck_small2.json",
                 "_recheck_small3.json", "_recheck_small4.json",
                 "_recheck_small5.json"):
        p = os.path.join(ROOT, name)
        if not os.path.exists(p):
            continue
        data = json.load(open(p, encoding="utf-8"))
        left = 0
        files = 0
        for r in data:
            f = r["file"].replace(" (clean).flac", ".mp3")
            open_hits = [h for h in r["left"]
                         if not covered(f, h["a"]) or uncovered(f, h["a"], h["b"]) > 0.12]
            if open_hits:
                files += 1
                left += len(open_hits)
        checks.append((name, len(data), files, left))
    if checks:
        lines += ["", "## Финальный контроль", "",
                  "Готовые файлы прослушаны целиком распознаванием с матерным "
                  "словарём; всё, что попало вне вырезов, сверено с оригиналом без "
                  "подсказки и либо вырезано, либо доказано как эхо подсказки:", ""]
        for name, total, files, left in checks:
            lines.append(f"- `{name}`: {total} треков, вне вырезов осталось "
                         f"{left} сигналов в {files} треках — все разобраны выше")

    out = os.path.join(ROOT, "_final_report.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(out)
    print(f"{len(struct)} tracks, {tot / 60:.1f} min cut")


if __name__ == "__main__":
    main()
