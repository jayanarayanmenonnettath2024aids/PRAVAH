"""Build a standalone offline Western DFC sensitivity explorer from the Python model."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .experiments.scenario_wdfc import base, sample, diverted
from .paths import OUTPUTS


def coefficients(B):
    road,rail,_,eta,_,_,_ = sample(B)
    groups = [dict(label="All 20 state pairs", rail=B.rail_t.sum()/1e6, value=B.road_cr.sum(), curve=[])]
    for row in B.itertuples():
        groups.append(dict(label=f"{row.orig.title()} → {row.dest.title()}",rail=row.rail_t/1e6,value=row.road_cr,curve=[]))
    for cost in range(31):
        shifts = diverted(road,rail,cost/100,eta)
        all_pairs = np.column_stack([shifts.sum(axis=1),shifts])
        bounds = np.percentile(all_pairs/1e6,[5,50,95],axis=0,method='nearest').T
        for group,band in zip(groups,bounds):
            group["curve"].append(band.tolist())
    return groups


def main():
    OUTPUTS.mkdir(exist_ok=True)
    data = json.dumps(coefficients(base()),ensure_ascii=False,separators=(',',':'))
    template = Path(__file__).with_name('planner.html').read_text()
    version = hashlib.sha256((template+data).encode()).hexdigest()[:12]
    html = template.replace('__DATA__',data).replace('__VERSION__',version)
    (OUTPUTS/'PRAVAH_Planner.html').write_text(html,encoding='utf-8')
    print("Planner release",version)


if __name__=='__main__':
    main()
