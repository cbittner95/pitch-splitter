"""For `python -m pitch_splitter`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.argv[0] = "pitch_splitter.py"  # what --help calls the program
    sys.exit(main())
