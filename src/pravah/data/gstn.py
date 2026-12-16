"""GSTN e-way bill statistics (gst.gov.in): monthly, by state of the supplier/recipient.

Columns per state-month: within-state, outgoing to other states, incoming from other
states; each with suppliers, number of e-way bills and assessable value (INR crore).
An independent publication from the DGCI&S state x state tables, so it can audit them.
"""
from __future__ import annotations

import pandas as pd

from ..paths import RAW as _RAW

RAW = _RAW / "gst_ewb"
COLS = ["code", "state", "year", "month", "in_sup", "in_n", "in_val",
        "out_sup", "out_n", "out_val", "inc_sup", "inc_n", "inc_val"]


def monthly(fy: str) -> pd.DataFrame:
    """fy like '2023-24'. Returns one row per state-month."""
    df = pd.read_excel(RAW / f"ewb-data-{fy}.xlsx", header=None, skiprows=4)
    df = df.iloc[:, :13]
    df.columns = COLS
    df = df[pd.to_numeric(df.code, errors="coerce").notna()].copy()
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["state"] = df.state.str.strip().str.upper()
    return df


def annual(fy: str) -> pd.DataFrame:
    """State totals for the financial year (value INR crore, bills)."""
    m = monthly(fy)
    return m.groupby("state")[["in_val", "out_val", "inc_val", "in_n", "out_n", "inc_n"]].sum()
