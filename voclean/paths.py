"""Where the tool reads music and where it keeps its state.

Nothing in the package hard-codes a folder: the two places are taken from the
environment, which the command line fills in from `--music` and `--work`
before any working module is imported.

    VOCLEAN_MUSIC   folder with the ORIGINAL tracks (never modified)
    VOCLEAN_WORK    folder for stems, temp wavs, json reports and overrides

Defaults: `./music` and `./voclean-work` under the current directory.
"""
import os

MUSIC = os.path.abspath(os.environ.get("VOCLEAN_MUSIC")
                        or os.path.join(os.getcwd(), "music"))
WORK = os.path.abspath(os.environ.get("VOCLEAN_WORK")
                       or os.path.join(os.getcwd(), "voclean-work"))
# Files often carry a download-site tag (track_site.com.mp3). Reports can drop
# it: VOCLEAN_SOURCE_SUFFIX=_site.com -- purely cosmetic, nothing else uses it.
SOURCE_SUFFIX = os.environ.get("VOCLEAN_SOURCE_SUFFIX", "")

os.makedirs(WORK, exist_ok=True)
