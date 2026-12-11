"""Offline dataset validation entry point; no models or indexes are accessed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset.validate import main

if __name__ == "__main__":
    main()
