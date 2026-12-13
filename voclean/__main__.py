"""`python -m voclean` — see cli.py for the commands."""
import sys

from .cli import main

# Windows consoles are not always UTF-8; never die on a track name.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

if __name__ == "__main__":
    sys.exit(main())
