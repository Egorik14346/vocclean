"""One entry point for the whole chain.

    python -m voclean [--music DIR] [--work DIR] <command> [options]

`--music` / `--work` may be given before or after the command; they only fill
the two environment variables in paths.py, nothing else is configured here.
"""
import importlib
import os
import sys

from . import __version__

COMMANDS = {
    "clean": ("clean_track", "вырезать мат из одного трека"),
    "batch": ("batch", "пройти папку целиком, отчёт в csv"),
    "audit": ("audit", "переслушать оригинал с мат-подсказкой"),
    "recheck": ("recheck", "переслушать готовый файл, найти недокрытое"),
    "coverage": ("coverage_audit", "сверить старые находки с текущими вырезами"),
    "covercheck": ("covercheck", "непокрытые места на оригинале, 2 модели"),
    "opencheck": ("opencheck", "остаточные находки, --rescore по вырезам"),
    "hitleak": ("hitleak", "каждую находку послушать в чистом файле"),
    "truth": ("truth", "вердикт по спорным местам"),
    "neutral": ("neutral_spot", "оригинал против чистого в одной точке"),
    "vocstem": ("vocstem", "вокал-стем и ASR на узком окне"),
    "deepfix": ("deepfix3", "починить длинные и ошибочные вырезы"),
    "restores": ("audit_restores", "проверить, что возвращённое чисто"),
    "verify": ("verify", "структурная проверка готовых файлов"),
    "report": ("report", "собрать _final_report.md"),
    "asr": ("asr", "dev: распознать wav в слова с таймингами"),
    "align": ("align", "dev: наложить известный текст на речь"),
    "blur": ("blur", "dev: старый способ замены слова"),
    "profanity": ("profanity", "dev: самотест словаря"),
}

NEEDS_MUSIC = {"audit", "recheck", "coverage", "covercheck", "opencheck",
               "hitleak", "truth", "neutral", "vocstem", "deepfix", "restores",
               "verify", "report"}

HELP = """voclean {ver} — убрать мат из трека, сохранив бит

  python -m voclean [--music DIR] [--work DIR] <команда> [опции]

  --music DIR   папка с ОРИГИНАЛАМИ (не изменяется); env VOCLEAN_MUSIC
  --work  DIR   папка для стемов, временных wav и json; env VOCLEAN_WORK
                по умолчанию ./music и ./voclean-work

Чистка:
  clean        вырезать мат из одного трека: --path FILE [--outdir DIR]
               [--format flac|wav|mp3] [--soft] [--keep-stems]
  batch        пройти папку целиком: [--music DIR] [--format flac] [--limit N]

Аудит (в этом порядке, каждый шаг читает json предыдущего):
  audit        переслушать оригинал с мат-подсказкой -> _audit_asr.json
  recheck      переслушать чистый файл -> _recheck*.json
  hitleak      каждую находку послушать в чистом файле -> _hitleak.json
  coverage     старые находки против текущих вырезов -> _coverage.json
  covercheck   непокрытые места на оригинале -> _covercheck.json
  opencheck    остаточные находки, --rescore -> _opencheck.json
  truth        вердикт по спорным местам -> _truth*.json
  vocstem      вокал-стем и ASR на узком окне
  neutral      оригинал и чистый файл в одной точке: <трек> <сек> ...
  deepfix      починить длинные вырезы: [--dry] [название ...]
  restores     проверить возвращённые куски -> _restore_audit.json
  verify       структура и длина готовых файлов [listen]
  report       собрать _final_report.md

dev: asr, align, blur, profanity
""".format(ver=__version__)


def _split_global(argv):
    """Pull --music/--work out of argv, wherever they stand."""
    music = work = None
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--music", "--work"):
            if i + 1 >= len(argv):
                raise SystemExit("%s needs a folder" % a)
            if a == "--music":
                music = argv[i + 1]
            else:
                work = argv[i + 1]
            i += 2
            continue
        if a.startswith("--music="):
            music = a.split("=", 1)[1]
        elif a.startswith("--work="):
            work = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    return music, work, rest


def _has_root(args):
    return "--root" in args or any(a.startswith("--root=") for a in args)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0
    if argv[0] in ("-V", "--version"):
        print(__version__)
        return 0

    music, work, rest = _split_global(argv)
    if not rest:
        print(HELP)
        return 2
    cmd, args = rest[0], rest[1:]
    if cmd not in COMMANDS:
        print("unknown command: %s\n" % cmd)
        print(HELP)
        return 2

    if music:
        os.environ["VOCLEAN_MUSIC"] = music
    if work:
        os.environ["VOCLEAN_WORK"] = work

    wants_help = any(a in ("-h", "--help") for a in args)
    if cmd in NEEDS_MUSIC and not wants_help:
        music_dir = os.environ.get("VOCLEAN_MUSIC") or os.path.join(os.getcwd(), "music")
        if not os.path.isdir(music_dir):
            raise SystemExit("music folder does not exist: %s\n"
                             "pass --music DIR or set VOCLEAN_MUSIC" % music_dir)
    if cmd in NEEDS_MUSIC or (cmd == "batch" and not _has_root(args)):
        music_dir = os.environ.get("VOCLEAN_MUSIC")
        if music_dir and not os.path.isdir(music_dir):
            raise SystemExit("music folder does not exist: %s" % music_dir)

    if cmd == "batch" and not _has_root(args):
        if not os.environ.get("VOCLEAN_MUSIC"):
            raise SystemExit("batch needs --music DIR or --root DIR")
        args += ["--root", os.environ["VOCLEAN_MUSIC"]]

    module = importlib.import_module("." + COMMANDS[cmd][0], __package__ or "voclean")
    sys.argv = [cmd] + args
    try:
        module.main()
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
