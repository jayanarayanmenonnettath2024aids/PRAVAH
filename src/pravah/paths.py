"""Filesystem locations. Override the data root with PRAVAH_DATA."""

from __future__ import annotations

import os
from pathlib import Path

DATA = Path(os.environ.get("PRAVAH_DATA", Path(__file__).resolve().parents[3] / "data"))
RAW = DATA / "raw"
DERIVED = DATA / "derived"
OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
