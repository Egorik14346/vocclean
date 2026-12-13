# voclean

[![ci](https://github.com/Egorik14346/vocclean/actions/workflows/ci.yml/badge.svg)](https://github.com/Egorik14346/vocclean/actions/workflows/ci.yml)

Вырезает нецензурные слова из трека и подставляет на их место инструментал:
слово исчезает полностью, бит и вокал вокруг продолжаются без паузы и без
«запикивания». Оригинал не меняется — рядом появляется
`Название (clean).flac`, 16 бит / 44.1 кГц, той же длины, сэмпл в сэмпл.

Главное, что здесь есть кроме самой чистки, — **аудит**: набор проходов,
которые переслушивают результат и ищут то, что проскочило. Whisper ошибается,
галлюцинирует и повторяет подсказку, поэтому «поставил и забыл» в этой задаче
не работает. Аудит — не приложение к скрипту, а половина проекта.

```
                        оригинал
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
   demucs: вокал      текст песни      whisper по вокалу
        │                  │                  │
        └────► forced alignment (CTC) по словам ◄──┘
                           │
                    окно по энергии вокала
                           │
              инструментал вместо слова + xfade 8 мс
                           │
                     FLAC 16/44.1, та же длина
                           │
                  ┌────────┴────────┐
                  ▼                 ▼
          клипы «до/после»      QA: whisper
          для прослушивания     по каждому вырезу
```

## Что это не делает

- Не «улучшает» звук: нет нормализации, лимитера и ресемплинга — только
  подмена участков и 16-битное округление.
- Не работает вслепую. Если текст песни не найден и вокал сильный, окна
  находятся по ASR, но точность ниже, и это видно в отчёте (`review`).
- Не гарантирует результат на любом материале: шёпот, сильный автотюн,
  хор, слова поверх бита без паузы, другой язык — всё это зоны риска,
  описанные в [docs/AUDIT.md](docs/AUDIT.md).
- Не трогает оригиналы: единственная запись — новый файл и папка с клипами.

## Требования

- Python 3.10+ (проверено на 3.12), Windows / Linux / macOS
- `ffmpeg` и `ffprobe` в `PATH`
- ~5 ГБ на модели: `faster-whisper` (base/small), `demucs` (htdemucs),
  `wav2vec2-large-xlsr-53-russian` для выравнивания
- GPU не обязателен. demucs идёт на GPU, если есть; ASR — на CPU (int8)

## Установка

```bash
git clone https://github.com/<you>/voclean
cd voclean
python -m venv .venv

# 1) torch под вашу машину (важно: сначала он)
#    GPU, CUDA 12.6:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
#    CPU:
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2) остальное
pip install -r requirements.txt        # или: pip install -e .
```

ffmpeg: `winget install Gyan.FFmpeg` (Windows), `brew install ffmpeg` (macOS),
`apt install ffmpeg` (Debian/Ubuntu).

## Быстрый старт

Один трек:

```bash
python -m voclean clean --path "/music/Трек.mp3"
```

Получится:

```
/music/Трек (clean).flac          результат
/music/_clean_check/Трек/         клипы chk_01.wav, chk_02.wav, ...
```

Каждый клип — это «до» и «после» одного выреза подряд, с паузой 0.35 с между
ними: слышно, что именно вырезано и что осталось.

Папка целиком:

```bash
python -m voclean batch --music "/music/маты" --format flac
```

Прогресс и ETA печатаются по треку, отчёт `_clean_report.csv` пишется после
каждого трека — прерывание не теряет сделанное.

Своя рабочая папка (стемы, временные wav, json-отчёты):

```bash
python -m voclean --work "/tmp/voclean-work" batch --music "/music"
```

## Как находится слово

1. **Теги** (`ffprobe`) → артист и название → текст песни (Genius, lyrics.ovh;
   кэш лежит в рабочей папке и в репозиторий не попадает).
   Нет текста — работаем по ASR, с пометкой о низкой уверенности.
2. **demucs htdemucs** делит микс на вокал и инструментал.
3. **Выравнивание.** Текст накладывается на вокал CTC-выравниванием
   (`wav2vec2-large-xlsr-53-russian`) — модель ищет самый вероятный путь
   символов по кадрам, а не угадывает слова. Поэтому мат получает реальное
   время, даже когда whisper слышит «ммм».
4. **Проверка звуком.** Каждая строка с матом оценивается по акустике. Если
   повторяющаяся строка звучит хуже остальных повторов — текст не совпадает
   с этой записью, и режется вся строка с пометкой `review`.
5. **Окно** уточняется по энергии вокала (тишина/дыхание вокруг слова).
6. **Подмена.** На месте слова — инструментал, стыки сшиваются кроссфейдом
   8 мс. Длина не меняется, громкость не трогается.
7. **QA.** Каждый вырез переслушивается whisper'ом до и после; результат
   виден в логе и в csv.

Подробности по шагам — [docs/PIPELINE.md](docs/PIPELINE.md).

## Аудит

Чистка — это первый шаг. Дальше результат надо переслушать другими проходами,
потому что ASR на смеси нестабилен: он слышит мат там, где его нет (эхо
подсказки, галлюцинация), и не слышит там, где он есть (шёпот, дисторшн).

Полный контур и порядок — [docs/AUDIT.md](docs/AUDIT.md). Коротко:

| команда | что делает | артефакт |
|---|---|---|
| `verify` | структура: длина, пик, области, где файлы отличаются | `_verify_structure.json` |
| `audit` | слушает **оригинал** с мат-подсказкой, считает, какая часть каждого слова осталась вне вырезов | `_audit_asr.json` |
| `recheck` | слушает **чистый** файл, ищет мат вне вырезов | `_recheck*.json` |
| `hitleak` | каждую находку слушает в чистом файле двумя моделями | `_hitleak.json` |
| `coverage` / `covercheck` | старые находки против текущих вырезов, проверка на оригинале | `_coverage.json`, `_covercheck.json` |
| `opencheck` | остаточные находки, `--rescore` по текущим вырезам | `_opencheck.json` |
| `truth` | вердикт по спорным местам | `_truth*.json` |
| `vocstem` | вокал-стем + ASR на узком окне — арбитр для спорных мест | stdout |
| `deepfix` | чинит длинные/ошибочные вырезы, уважает `overrides.json` | `_deepfix_report.json` |
| `restores` | проверяет, что возвращённые куски действительно чисты | `_restore_audit.json` |
| `report` | собирает человеческий отчёт | `_final_report.md` |

Правило проекта: **находка не считается ложной, пока её не проверили на
вокал-стеме в узком окне.** Широкое окно whisper «досочиняет» мат из
соседних звуков — это проверено на реальных треках.

## Ручные правки

Если трек требует вмешательства (слово, которого нет в тексте; строка,
которую нельзя резать целиком; ложное срабатывание), это записывается в
`overrides.json` в рабочей папке:

```json
{
  "Артист - Трек.mp3": {
    "add": [[92.6, 93.4, "слово"]],
    "keep": [[107.5, 110.5]]
  }
}
```

- `add` — вырезать ровно это окно, слово в кавычках только для человека;
- `keep` — никогда не резать этот участок;
- `replace_all: true` — не переслушивать уже существующие вырезы, оставить их.

Пример — [examples/overrides.example.json](examples/overrides.example.json).
Правило: после любой ручной правки файл надо **заново прогнать через аудит** —
`deepfix` умеет незаметно потерять законный вырез.

## Настройки

| переменная | по умолчанию | смысл |
|---|---|---|
| `VOCLEAN_MUSIC` | `./music` | папка с оригиналами (то же, что `--music`) |
| `VOCLEAN_WORK` | `./voclean-work` | стемы, временные wav, json (то же, что `--work`) |
| `VOCLEAN_EXTRA_WORDS` | — | свои слова через запятую: `"fuck,shit"` |
| `VOCLEAN_SOURCE_SUFFIX` | — | тег сайта в именах файлов, убирается в отчёте: `"_site.com"` |
| `DEMUCS_DEVICE` | авто | `cuda` или `cpu` для demucs |
| `ASR_DEVICE` / `ASR_COMPUTE` | `cpu` / `int8` | whisper |
| `ASR_SWEEP` | `0` | `1` — дополнительный проход по вокалу (ad-lib мат вне текста) |
| `FA_DEVICE` | `cpu` | устройство для CTC-выравнивания |
| `QA` | `1` | `0` — не переслушивать каждый вырез (быстрее, не рекомендуется) |

## Что мы проверили

Набор из 55 русских треков (4.7 минуты вырезанного суммарно). После полного
контура: длина у всех файлов совпадает с оригиналом, формат 16/44.1, пик не
выше исходного (кроме 16-битного округления), и ни одной подтверждённой
утечки мата. Оставались ложные срабатывания whisper — все разобраны вручную
на вокал-стеме и записаны в отчёт как «разобрано вручную». Ни один из них не
был настоящим матом.

Это не значит «работает на любом треке», но значит, что контур аудита
доводит набор до состояния «каждое оставшееся срабатывание объяснено».

## Структура

```
voclean/
  paths.py         откуда читать музыку и где держать состояние
  cli.py           python -m voclean <команда>
  asr.py           faster-whisper → слова с таймингами
  profanity.py     словарь мата + защита от ложных («ехать», «сумка»)
  fa.py            CTC forced alignment (wav2vec2)
  linespot.py      поиск строки в звуке и проверка оценки
  align.py         сопоставление токенов текста и ASR
  lyrics.py        текст песни + локальный кэш
  clean_track.py   демуксы, окна, рендер, клипы, QA
  batch.py         папка целиком + csv
  audit.py         аудит оригинала
  recheck.py       аудит чистого файла
  hitleak.py       проверка каждой находки в чистом файле
  coverage_audit.py / covercheck.py / opencheck.py
  truth.py / neutral_spot.py / vocstem.py
  deepfix3.py      ремонт вырезов
  audit_restores.py
  verify.py        структурная проверка
  report.py        итоговый отчёт
docs/              метод, аудит, словарь
examples/          формат overrides.json
```

## Лицензия

MIT — см. [LICENSE](LICENSE). Пользуйтесь, меняйте, присылайте PR.

## English

`voclean` removes profanity from songs by substituting the instrumental stem
(demucs) for the exact word span, with an 8 ms crossfade. The output is a
separate FLAC, same length and format, never a modified original. Word spans
come from CTC forced alignment of the known lyrics plus whisper, verified
acoustically; `_clean_check/` holds before/after clips for every cut.

What makes it different from a one-shot script: a full re-listening audit
(`audit`, `recheck`, `hitleak`, `coverage`, `opencheck`, `truth`, `vocstem`)
that finds both missed words and whisper hallucinations, with a rule that no
flag is dismissed until the isolated vocal stem is checked in a narrow window.

```bash
python -m voclean clean --path track.mp3
python -m voclean batch --music /music/album
```

Requires Python 3.10+, ffmpeg, ~5 GB of model weights. MIT licensed.
