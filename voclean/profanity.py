"""Russian profanity matcher.

Matches are token-based: text is lowercased, ё->е is NOT applied (ёб and еб both
handled), punctuation stripped. Returns list of (word, severity).

severity: 'hard' = cut by default, 'soft' = optional (mild words).

Extra words (another language, or something this list misses) can be added
without touching the code:

    VOCLEAN_EXTRA_WORDS="fuck,shit,mierda"
"""
import os
import re

HARD = [
    # хуй family
    r"(?:на|по|ни|за|с|о|а|от|про|у|в|вы|до|пере|под|раз|из|об|при|не)?ху[йяюеё]\w*",
    # пизда family
    r"(?:рас|вы|за|с|от|про|у|до)?пизд\w*",
    # блядь family (бляха/блямба excluded by the suffix set)
    r"бля(?:дь|ди|дей|дям|дью|дский|дская|дское|дские|дство|ть|т)?",
    # сука
    r"сук[аиуеой]\w*|сучар\w*|сучат\w*",
    # ебашить / ебашит / заебашил
    r"(?:за|на|по|вы|до|от|про|пере)?[её]баш\w*",
    # член (slang), but not членство/членов... actually членов is a form
    r"член(?:а|у|ом|е|ы|ов|ам|ами|ах)?\b",
    # долбоёб, ёбанный, ебучий
    r"долбо[её]б\w*",
    r"[её]банн\w*",
    r"[её]бучий|[её]бучая|[её]бучие|[её]бучее",
    # мудак
    r"муд(?:ак|ака|аку|аки|аков|акам|ила|илы|иле|илу|ло|ла)\w*",
    # гандон / презерватив
    r"гандон\w*|гондон\w*",
    # залупа
    r"залуп\w*",
    # шлюха
    r"шлюх\w*",
    # дрочить
    r"дроч\w*|подроч\w*",
    # пидор
    r"пидор\w*|пидар\w*|педик\w*|пидрил\w*",
    # мразь / тварь
    r"мраз\w*|твар\w*",
    # говно
    r"говн\w*|говен\w*|говё\w*",
    # жопа
    r"жоп\w*",
]

# еб/ёб family: only words that START with еб/ёб or with a known profane prefix,
# so that себе / тебе / небо / хлеб / гребень / потребность never match.
EB_STEMS = (
    "ать|ал|ала|али|ало|ан|ана|ано|аны|аный|аная|аное|аные|аным|ануть|анутый|"
    "анутая|анутые|анутых|ись|ись|лан|ланы|лану|ля|ли|отня|ство|ут|у|ешь|ет|ёт|"
    "ем|ёте|ну|нул|нула|нули|нутый|нутая|нутое|нутые|нутых|нуть|ните|нись|"
    "ок|ока|оки|ков|ка|ки|ище|ища|ов|ова|а|о|и|"
    "ань|ани|аньте"
)
EB_PREFIX = "за|на|до|отъ|объ|про|разъ|съ|с|у|по|вы|пере|при|подъ|взъ|изъ|недо|осто|воз|низ|пре|"
EB = r"(?:%s)?[её]б(?:%s)\b" % (EB_PREFIX, EB_STEMS)
EB_BARE = r"\b(?:%s)?[её]б\b" % EB_PREFIX
HARD.append(EB)
HARD.append(EB_BARE)
# reflexive / imperfective forms: ебемся, ебаемся, ебутся, ебался ...
HARD.append(re.compile(
    r"(?:%s)?[её]б(?:емся|ёмся|аемся|утся|ются|етесь|ётесь|"
    r"ался|алась|ались|алось)\b" % EB_PREFIX))
# other roots and derivatives listed by Plutser-Sarno / Mokienko
HARD.extend(re.compile(p) for p in [
    r"манда\b|манды\b|мандой\b|мандами\b|мандах\b|манду\b",
    r"елда\w*",
    r"муде|муды|мудой|мудами",
    r"ебизд\w*|ебст\w*|ебальник\w*|ебатур\w*|еблив\w*",
    r"приёблив\w*|поебон\w*|ёбарь\w*|заёб\b",
    r"остоебен\w*|остоебет\w*",
    r"хули\b|хуля\b|хуль\b|хулё\b",
    r"траха\w*|трахну\w*|трахан\w*|перетраха\w*",
    r"сиськ\w*|сисек\b|сиска\b|сисью\b",
    r"шалав\w*|давалк\w*",
    r"шлюшк\w*|шлюшечк\w*",
    r"сук\b",
])

SOFT = [
    r"хер\w*",          # похер, херня, нахер -- but not Херсон
    r"дерьм\w*",
    r"срать|сру|срёт|срал\w*|засра\w*|насра\w*",
    r"ссать|ссу|ссыт|ссани\w*",
    r"жрать\w*",
]

WHITELIST = {
    "херсон", "херсона", "херсоне", "херсонский",
    "бляха", "бляхи", "бляхой", "бляхами", "бляшка", "бляшки",
    "блямба", "блямбы", "блямбе", "блямбой",
    "суковатый", "суковатая", "суковатое", "суковатые",
    "сукно", "сукна", "сукном", "суккуб",
    "мудахарь",  # всякое бывает
    "говядина", "говядины", "говяжий",
    "тварь",  # оставлено намеренно? нет -- уберём из вайтлиста ниже
}
WHITELIST.discard("тварь")

HARD_RE = [re.compile(p) for p in HARD]
SOFT_RE = [re.compile(p) for p in SOFT]

# extra words from the environment: matched as a prefix so endings still hit
EXTRA = [w.strip().lower().replace("ё", "е")
         for w in os.environ.get("VOCLEAN_EXTRA_WORDS", "").split(",") if w.strip()]
HARD_RE.extend(re.compile(re.escape(w) + r"\w*") for w in EXTRA)

TOKEN = re.compile(r"[А-Яа-яЁёA-Za-z][\w'’-]*")


def tokenize(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(text)]


def normalise(word):
    w = word.lower().replace("ё", "е")
    w = w.strip("-'’")
    return w


def classify(word):
    """'hard' | 'soft' | None for a single token"""
    w = normalise(word)
    if not w or w in WHITELIST:
        return None
    if any(r.fullmatch(w) for r in HARD_RE):
        return "hard"
    if any(r.fullmatch(w) for r in SOFT_RE):
        return "soft"
    # forms with endings we did not enumerate: try prefix match on hard roots
    if any(r.match(w) and len(w) - len(r.match(w).group(0)) <= 3 for r in HARD_RE):
        return "hard"
    return None


def find(text, soft=False):
    """[(word, severity)] in order of appearance"""
    out = []
    for w, _, _ in tokenize(text):
        sev = classify(w)
        if sev == "hard" or (sev == "soft" and soft):
            out.append((w, sev))
    return out


# canonical spellings, used only to catch words whisper misheard
CANON = [
    "пизда", "пиздато", "пиздец", "пиздит", "пиздатый",
    "хуй", "хуя", "хую", "хуе", "хуйня", "нахуй", "похуй", "охуенно", "ахуеть",
    "сука", "блядь", "бля", "ебать", "ебал", "ебу", "заебал", "уебок", "еблан",
    "отъебись", "ебнутый", "мудак", "гондон", "залупа", "шлюха", "пидор",
    "мразь", "тварь", "говно", "жопа", "дрочить",
    "ебашит", "ебашить", "ебашу", "член", "ёбанный", "ебучий", "долбоёб",
    "ебемся", "ебёмся", "ебаемся", "ебутся", "ебался", "ебалась", "ебались",
    "манда", "елда", "муде", "муды", "ебальник", "ебатура", "ёбарь", "заёб",
    "хули", "трахаю", "трахал", "трахаться",
    "шалавы", "давалки", "шлюшка",
]


def _lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ordinary words that sit one letter away from a swear word: "ехать" vs "ебать",
# "музы" vs "муды", "суша/сумка/щука" vs "сука". Never fuzzy-matched.
INNOCENT = {
    "ехать", "еду", "едет", "едем", "едете", "едешь", "едут", "едят", "ехал",
    "ехала", "ехали", "ехало", "поехать", "уехать", "приехать", "заехать",
    "переехать", "доехать", "объехать", "въехать", "съехать", "наехать",
    "музы", "муза", "музу", "музой", "музе", "музами", "музам",
    "суша", "суши", "сушу", "сушей", "суше",
    "сумка", "сумки", "сумку", "сумке", "сумкой", "сумкам", "сумками",
    "щука", "щуки", "щуку", "щукой",
    "хула", "хулы", "хуле", "хулой",
}


def fuzzy(word):
    """swear word whisper likely meant, or None; tolerant to 1-2 letters"""
    w = normalise(word)
    if len(w) < 4 or w in INNOCENT:
        return None
    best = None
    for c in CANON:
        if c[0] != w[0]:
            continue
        lim = 2 if len(c) >= 7 else 1
        d = _lev(w, c)
        if d <= lim and (best is None or d < best[1]):
            best = (c, d)
    return best[0] if best else None


SAMPLES = [
    "Ты выглядишь пиздато на больших плакатах",
    "Уйди в себя, блядь, я ебал этот мир",
    "Мне похуй, сука, нахуй этот хлеб и небо",
    "Себе тебе небо хлеб гребень потребность лебедь",
    "Я бляха-муха, еду в Херсон, сукно и говядина",
    "заебал, уёбок, ёбнутый, наебал, отъебись, еблан",
    "Ебать, как же это охуенно",
]


def main():
    """self-test: the lines with mat must match, the innocent ones must not"""
    for s in SAMPLES:
        print(f"{s}\n   -> {find(s, soft=True)}")


if __name__ == "__main__":
    main()
