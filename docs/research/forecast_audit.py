"""Describe directional imbalance and evaluate a rolling empirical error threshold using only past outcomes."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from pravah.experiments.monthly_rollforward import panel
from pravah.paths import OUTPUTS

root = Path(__file__).parent
totals = panel().loc['2023-04':].groupby(level=0)[['out_val','inc_val']].sum()
totals['out_over_in'] = totals.out_val/totals.inc_val
totals.to_csv(root/'gst_balance.csv')
print(totals.out_over_in.describe())
raw = pd.read_csv(OUTPUTS/'monthly_rollforward_all.csv')
scores = raw[raw.method.str.startswith(('SNg','pooled'))]
results = []
for (method,series,h), group in scores.groupby(['method','series','h']):
    for r in group.tail(12).itertuples():
        # Only earlier errors whose targets were already observed at issue month.
        hist = group.loc[group.target<=r.origin].tail(24)
        assert len(hist)==24 and (hist.target<r.target).all()
        threshold = np.sort(hist.wape)[math.ceil(.9*(len(hist)+1))-1]
        results.append(dict(method=method,series=series,h=h,target=r.target,origin=r.origin,
                            threshold=threshold,wape=r.wape,below=r.wape<=threshold))
out = pd.DataFrame(results)
out.to_csv(root/'forecast_thresholds.csv',index=False)
summary=out.groupby(['method','series','h']).agg(hits=('below','sum'),n=('below','size'),
                                                 median_threshold=('threshold','median'))
summary.to_csv(root/'forecast_threshold_summary.csv')
print(summary.to_string())
