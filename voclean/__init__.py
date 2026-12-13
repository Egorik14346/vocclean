"""voclean — remove swear words from songs without touching the beat.

The package is a toolkit, not a single script: `clean` does the work, the
`audit` family re-listens to the result and looks for anything that slipped
through.  Everything is driven from the command line:

    python -m voclean clean --path track.mp3
    python -m voclean batch --music /music --format flac
    python -m voclean audit --music /music

See README.md for the full chain and docs/AUDIT.md for what each step proves.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
