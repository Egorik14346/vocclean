"""The matcher must catch real words and never touch innocent look-alikes."""
import importlib

import pytest

from voclean import profanity as P

MAT = [
    "пиздато", "блядь", "бля", "ебал", "похуй", "сука", "нахуй", "охуенно",
    "заебал", "уёбок", "ёбнутый", "наебал", "отъебись", "еблан", "хули",
    "шлюха", "дрочить", "сиськи", "шалавы", "жопа", "мудак", "говно",
    "ебемся", "пиздец", "залупа", "гандон", "пидор", "мразь", "тварь",
]

CLEAN = [
    # один-два символа от мата
    "ехать", "поеду", "уехать", "себе", "тебе", "небо", "хлеб", "гребень",
    "потребность", "лебедь",
    # вайтлист
    "херсон", "бляха", "сукно", "говядина", "суковатый",
    # соседи по буквам
    "сумка", "музы", "щука", "хула", "полчаса", "hangover",
]


@pytest.mark.parametrize("word", MAT)
def test_hard_words_are_caught(word):
    assert P.classify(word) == "hard"


@pytest.mark.parametrize("word", CLEAN)
def test_innocent_words_are_not_caught(word):
    assert P.classify(word) is None


@pytest.mark.parametrize("word", ["ехать", "сумка", "музы", "херсон", "бляха"])
def test_fuzzy_never_touches_innocent(word):
    assert P.fuzzy(word) is None


def test_fuzzy_catches_whisper_mishearing():
    assert P.fuzzy("пахуй") == "похуй"
    assert P.fuzzy("пиздет") == "пиздец"
    # short words tolerate one edit only: "песдец" is two edits away
    assert P.fuzzy("песдец") is None


def test_find_returns_order_and_severity():
    assert P.find("Мне похуй, сука, нахуй этот хлеб") == [
        ("похуй", "hard"), ("сука", "hard"), ("нахуй", "hard")]


def test_soft_words_need_the_flag():
    assert P.classify("дерьмо") == "soft"
    assert [w for w, _ in P.find("это дерьмо")] == []
    assert [w for w, _ in P.find("это дерьмо", soft=True)] == ["дерьмо"]


def test_extra_words_from_env(monkeypatch):
    monkeypatch.setenv("VOCLEAN_EXTRA_WORDS", "fuck,shit")
    importlib.reload(P)
    try:
        assert P.classify("fucking") == "hard"
        assert P.classify("shit") == "hard"
        assert P.classify("shift") is None      # not a prefix match
        assert P.classify("сука") == "hard"     # russian list still works
    finally:
        monkeypatch.delenv("VOCLEAN_EXTRA_WORDS")
        importlib.reload(P)
