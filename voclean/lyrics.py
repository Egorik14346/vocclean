"""Fetch song lyrics by artist+title, with an on-disk cache.

Sources: Genius (search API + page), lyrics.ovh. Returns cleaned text or None.
"""
import hashlib
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

from . import paths

CACHE = os.path.join(paths.WORK, "lyrics_cache")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/125.0 Safari/537.36")
S = requests.Session()
S.headers.update({"User-Agent": UA, "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8"})

SECTION = re.compile(r"\[[^\]]*\]")

JUNK = [re.compile(p, re.IGNORECASE) for p in (
    r"^\s*\d*\s*contributors?.*$",
    r"^.*you might also like.*$",
    r"^translations?.*$",
    r"^.*\bromanization\b.*$",
    r"^\s*embed\s*$",
    r"^\s*read more\s*$",
    r"^\s*\d+\s*$",
)]


def _norm(s):
    s = s.lower().replace("ё", "е")
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"\b(feat|ft|prod|remix|version|radio edit)\b.*$", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _sim(a, b):
    import difflib
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _slug(artist, title):
    h = hashlib.md5(f"{artist}|{title}".lower().strip().encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^\w\s-]", "", f"{artist} {title}")[:60].strip().replace(" ", "_")
    return f"v2_{safe}_{h}.txt"


def clean(text):
    text = text.replace("\r", "")
    text = SECTION.sub("\n", text)          # [Куплет 1], [Припев]
    text = re.sub(r"[ \t]+", " ", text)
    lines = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if any(r.match(ln) for r in JUNK):
            continue
        if ln.lower().endswith("lyrics") and len(ln.split()) <= 8:
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


def from_genius(artist, title):
    q = f"{artist} {title}"
    r = S.get("https://genius.com/api/search/multi", params={"per_page": 5, "q": q}, timeout=20)
    if r.status_code != 200:
        return None
    try:
        sections = r.json()["response"]["sections"]
    except Exception:
        return None
    hits = []
    for sec in sections:
        for hit in sec.get("hits") or []:
            res = hit.get("result") or {}
            if res.get("url"):
                hits.append(res)
    if not hits:
        return None
    # pick the hit whose title/artist actually match, not just the first result
    scored = []
    for res in hits:
        ts = _sim(res.get("title", ""), title)
        ar = (res.get("primary_artist") or {}).get("name", "")
        as_ = _sim(ar, artist) if ar else 0.0
        scored.append((ts * 2 + as_, ts, res))
    scored.sort(key=lambda x: -x[0])
    best_score, best_ts, best = scored[0]
    if best_ts < 0.55:
        return None
    url = best["url"]
    page = S.get(url, timeout=25)
    if page.status_code != 200:
        return None
    soup = BeautifulSoup(page.text, "lxml")
    parts = soup.select('div[data-lyrics-container="true"]')
    if not parts:
        return None
    chunks = []
    for p in parts:
        for br in p.find_all("br"):
            br.replace_with("\n")
        chunks.append(p.get_text())
    return clean("\n".join(chunks))


def from_ovh(artist, title):
    r = S.get(f"https://api.lyrics.ovh/v1/{requests.utils.quote(artist)}/"
              f"{requests.utils.quote(title)}", timeout=20)
    if r.status_code != 200:
        return None
    try:
        return clean(r.json().get("lyrics", ""))
    except Exception:
        return None


def get(artist, title, refresh=False):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, _slug(artist, title))
    if os.path.exists(path) and not refresh:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
        return txt or None
    for fn in (from_genius, from_ovh):
        try:
            txt = fn(artist, title)
        except Exception as e:
            print(f"  {fn.__name__} error: {type(e).__name__}", file=sys.stderr)
            txt = None
        if txt and len(txt) > 60:
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
            return txt
        time.sleep(0.4)
    with open(path, "w", encoding="utf-8") as f:
        f.write("")
    return None


if __name__ == "__main__":
    import csv
    rows = []
    with open(os.path.join(paths.WORK, "inventory.csv"),
              encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    ok = 0
    for r in rows[:limit]:
        t = get(r["artist"], r["title"])
        status = "OK " if t else "MISS"
        ok += bool(t)
        print(f"{status} {r['artist']} - {r['title']}  ({len(t) if t else 0} chars)")
        if t:
            print("     " + t.split("\n")[0][:100])
    print(f"\n{ok}/{limit} found")
