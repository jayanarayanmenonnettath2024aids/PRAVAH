"""DGCI&S rail tables I and V. Detect moving headers and check each pair, including internal flows."""
from functools import lru_cache
import numpy as np
import pandas as pd
from .dgcis import _find_row, _rail_file
from ..paths import RAW
from ..zones import norm_state

YEARS = ("2021-22", "2022-23", "2023-24", "2024-25")


def table_path(fy, table):
    if fy not in YEARS or table not in ('I', 'V'):
        raise ValueError('Unknown rail release or table')
    if fy == YEARS[-1]:
        return _rail_file({'I':'1','V':'5'}[table])
    root = RAW / 'dgcis_rail_river_air' / ('rail_' + fy.replace('-', '_'))
    return root / f'DGCIS_rail_Table_{table}_{fy}.xlsx'


def parse(df, table):
    hr = _find_row(df, 'From State')
    dest = next(i for i, v in enumerate(df.iloc[hr]) if 'FROM STATE' in str(v).upper())
    start = dest + (3 if table == 'V' else 1)
    states = [norm_state(x) for x in df.iloc[hr, start:]]
    if 'TOTAL' in states[-1] or (states[-1] == 'NAN' and 'TOTAL' in norm_state(df.iloc[hr+1,-1])):
        states.pop()
    if len(set(states)) != len(states) or 'NAN' in states:
        raise ValueError('Invalid origin headers')
    rows = []
    to = None
    for row in df.iloc[hr+1:].itertuples(index=False, name=None):
        if isinstance(row[dest],str) and row[dest].strip():
            label = norm_state(row[dest])
            to = None if label.startswith('TO STATE') else label
        if not to or 'TOTAL' in to:
            continue
        if table == 'V' and pd.isna(row[dest+1]) and all(pd.isna(v) for v in row[start:]):
            continue
        ch = int(row[dest+1]) if table == 'V' else 0
        for state, val in zip(states, row[start:]):
            if pd.isna(val) or val == 0:
                continue
            if not np.isfinite(float(val)) or float(val)<0:
                raise ValueError('Invalid rail tonnes')
            rows.append((state,to,ch,float(val)))
    if not rows:
        raise ValueError('Empty rail table')
    return pd.DataFrame(rows,columns=['orig','dest','chapter','tonnes'])


@lru_cache(maxsize=4)
def load(fy):
    one, five = [parse(pd.read_excel(table_path(fy,t),header=None),t) for t in ('I','V')]
    def totals(x):
        return x.groupby(['orig','dest']).tonnes.sum()
    gap = totals(one).sub(totals(five),fill_value=0).abs()
    if gap.max() > 1.0:
        raise ValueError(f'{fy} rail conflict at {gap.idxmax()}: {gap.max()} tonnes')
    return five, dict(total_tonnes=one.tonnes.sum(),max_pair_gap_t=float(gap.max()),pairs=len(gap))
