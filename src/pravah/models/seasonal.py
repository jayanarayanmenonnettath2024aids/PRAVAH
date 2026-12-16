"""Shared seasonal forecasts for monthly GST values, in crore rupees."""
import numpy as np

RULE = "seasonal-growth-v2"
# Smallest nonzero value in the spreadsheets is 0.0001 crore.
MIN_HISTORY = 1e-4


def predict(history, h=1, *, pooled_weight=0.0):
    """Only accepts data up to the issue month. Sparse series revert to seasonal naive."""
    x = np.asarray(history, dtype=float)
    if x.ndim != 2 or len(x) < 15 or not 1 <= h <= 12 or not 0 <= pooled_weight <= 1:
        raise ValueError("Expected at least 15 months, 1–12 month horizon and valid pooling weight")
    recent = x[-15:]
    if not np.isfinite(recent).all() or (recent < 0).any():
        raise ValueError("Incomplete or invalid state-month values in forecast window")
    num, den = x[-3:].sum(0), x[-15:-12].sum(0)
    fallback = den < MIN_HISTORY
    ratio = np.divide(num, den, out=np.ones_like(num), where=~fallback)
    if pooled_weight and den.sum() >= MIN_HISTORY:
        ratio = np.where(fallback, 1., (1-pooled_weight)*ratio + pooled_weight*num.sum()/den.sum())
    return x[h-13] * ratio, fallback
