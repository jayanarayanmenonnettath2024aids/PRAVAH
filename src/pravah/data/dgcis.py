"""Loaders for DGCI&S inter-state movement publications.

- Road (e-way bill based) FY2023-24: value in INR crore.
  Tab I  : state x state matrix (from = columns, to = rows)
  Tab III: chapter x state OUTWARD (inter-state) value
  Tab IV : chapter x state INWARD (inter-state) value
  Tab V  : chapter x state INTERNAL (intra-state) value
- Rail FY2024-25: quantity in tonnes.
  Table I : state x state matrix
  Table V : (to state, chapter) x from state

All loaders return tidy pandas frames with normalised state names
(see zones.norm_state). Raw files are treated as untrusted data.
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from ..paths import RAW
from ..zones import norm_state

ROAD_XLSX = RAW / "dgcis_eway" / "eway_2023-24.xlsx"
RAIL_DIR = RAW / "dgcis_rail_river_air" / "rail_2024_25"


def _find_row(df: pd.DataFrame, text: str) -> int:
    for r in range(min(len(df), 15)):
        if any(text.lower() in str(v).lower() for v in df.iloc[r].tolist()):
            return r
    raise ValueError(f"header containing {text!r} not found")


# ---------------------------------------------------------------- road (value)

def road_state_matrix(path=ROAD_XLSX) -> pd.DataFrame:
    """Long frame: orig, dest, value_cr (road, FY2023-24)."""
    df = pd.read_excel(path, sheet_name=0, header=None)
    hr = _find_row(df, "From State")
    from_states = [norm_state(v) for v in df.iloc[hr, 2:].tolist()]
    rows = []
    for r in range(hr + 2, len(df)):
        to = df.iloc[r, 1]
        if not isinstance(to, str) or "total" in to.lower():
            continue
        for c, fs in enumerate(from_states, start=2):
            if not isinstance(fs, str) or fs in ("NAN", "") or "TOTAL" in fs:
                continue
            v = pd.to_numeric(df.iloc[r, c], errors="coerce")
            if pd.notna(v) and v > 0:
                rows.append((fs, norm_state(to), float(v)))
    return pd.DataFrame(rows, columns=["orig", "dest", "value_cr"])


def _chapter_by_state(sheet: int, path=ROAD_XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    hr = _find_row(df, "CHAPTER CODE")
    states = [norm_state(v) for v in df.iloc[hr, 3:].tolist()]
    rows = []
    for r in range(hr + 1, len(df)):
        ch = pd.to_numeric(df.iloc[r, 1], errors="coerce")
        if pd.isna(ch):
            continue
        for c, s in enumerate(states, start=3):
            if not isinstance(s, str) or "TOTAL" in s or s == "NAN":
                continue
            v = pd.to_numeric(df.iloc[r, c], errors="coerce")
            if pd.notna(v) and v > 0:
                rows.append((int(ch), s, float(v)))
    return pd.DataFrame(rows, columns=["chapter", "state", "value_cr"])


def road_outward() -> pd.DataFrame:
    return _chapter_by_state(2)


def road_inward() -> pd.DataFrame:
    return _chapter_by_state(3)


def road_internal() -> pd.DataFrame:
    return _chapter_by_state(4)


# ---------------------------------------------------------------- rail (tonnes)

def _rail_file(prefix: str) -> str:
    hits = sorted(glob.glob(str(RAIL_DIR / f"{prefix}_*")))
    hits = [h for h in hits if "_" in h.split("/")[-1]]
    if not hits:
        raise FileNotFoundError(f"rail table {prefix} not found in {RAIL_DIR}")
    return hits[-1]


def rail_state_chapter_cube() -> pd.DataFrame:
    """Long frame: orig, dest, chapter, tonnes (rail, FY2024-25, Table V)."""
    from .rail_history import load
    return load("2024-25")[0].copy()


def river_state_chapter_cube() -> pd.DataFrame:
    """Long frame: orig, dest, chapter, tonnes (river / IWT, FY2024-25, Table XIII). Same layout as Table V."""
    return _state_chapter_cube("13")


def _state_chapter_cube(prefix: str) -> pd.DataFrame:
    df = pd.read_excel(_rail_file(prefix), header=None, engine="openpyxl")
    hr = _find_row(df, "From State")
    from_states = {c: norm_state(df.iloc[hr, c]) for c in range(5, df.shape[1]) if isinstance(df.iloc[hr, c], str)}
    rows, to = [], None
    for r in range(hr + 1, len(df)):
        if isinstance(df.iloc[r, 2], str) and df.iloc[r, 2].strip():
            to = norm_state(df.iloc[r, 2])
        ch = pd.to_numeric(df.iloc[r, 3], errors="coerce")
        if to is None or pd.isna(ch):
            continue
        for c, fs in from_states.items():
            v = pd.to_numeric(df.iloc[r, c], errors="coerce")
            if pd.notna(v) and v > 0:
                rows.append((fs, to, int(ch), float(v)))
    return pd.DataFrame(rows, columns=["orig", "dest", "chapter", "tonnes"])


def to_cube(long: pd.DataFrame, value: str, states: list[str] | None = None,
            chapters: list[int] | None = None) -> tuple[np.ndarray, list[str], list[int]]:
    """Dense [orig, dest, chapter] array from a long frame."""
    states = states or sorted(set(long.orig) | set(long.dest))
    chapters = chapters or sorted(set(long.chapter))
    si = {s: i for i, s in enumerate(states)}
    ki = {k: i for i, k in enumerate(chapters)}
    x = np.zeros((len(states), len(states), len(chapters)))
    for o, d, k, v in long[["orig", "dest", "chapter", value]].itertuples(index=False):
        if o in si and d in si and k in ki:
            x[si[o], si[d], ki[k]] += v
    return x, states, chapters
