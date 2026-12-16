"""Exploratory rail backtest. Generate past-only forecasts before opening the next table."""
from pathlib import Path
import numpy as np
import pandas as pd
from pravah.data import rail_history as H
from pravah.models.distribution import cpc, furness_3d
from pravah.data.dgcis import to_cube
from pravah.experiments.rail_recovery import margins
from pravah.experiments.rail_history import reconstruct


def read(year):
    df = H.load(year)[0]
    return df[df.orig != df.dest].groupby(['orig','dest','chapter']).tonnes.sum()


def forecasts(older, previous):
    growth = previous.sum() / older.sum()
    return {'persistence': previous, 'half_growth': previous * (1 + growth) / 2,
            'average': (previous.add(older,fill_value=0))/2,
            'memory': previous.mul(.95).add(older * growth * .05,fill_value=0)}


def main():
    rows = []
    for i in (2,3):
        older, previous = [read(y) for y in H.YEARS[i-2:i]]
        candidates = forecasts(older, previous)
        fy = H.YEARS[i]
        observed = read(fy)
        def record(name, scope, pred, truth, prior):
            new = prior == 0
            added = np.minimum(pred[new],truth[new]).sum()
            rows.append(dict(fy=fy,scope=scope,method=name,cpc=cpc(pred, truth),
                        absolute_error_Mt=np.abs(pred-truth).sum()/1e6,
                        new_overlap_pct=100*added/truth[new].sum(),
                        false_positive_Mt=pred[truth==0].sum()/1e6,
                        total_bias_pct=100*(pred.sum()/truth.sum()-1)))
        for name, pred in candidates.items():
            # Align only for scoring. Preserve predictions even on vanished chapters.
            ix = pred.index.union(observed.index)
            record(name, 'past_only', *[s.reindex(ix,fill_value=0).to_numpy() for s in (pred,observed,previous)])
        df = pd.concat([older,previous,observed]).reset_index()
        states = sorted(set(df.orig)|set(df.dest))
        chapters = sorted(set(df.chapter))
        a,b,y = [to_cube(s.reset_index(),'tonnes',states,chapters)[0] for s in (older,previous,observed)]
        _, pair, out, inc, _ = margins(y)
        base, est, _ = reconstruct(b,pair,out,inc)
        record('one_year', 'with_controls', est,y,b)
        for name,w in [('two_years', a),('return_only', a*(b==0))]:
            seed = .95*b*y.sum()/b.sum() + .025*base + .025*w*y.sum()/a.sum()
            if name=='return_only':
                seed += .025*base*(1-w.sum()/a.sum())
            pred,_ = furness_3d(seed,pair,out,inc,iters=30000)
            for axis,target in [(2,pair),(1,out),(0,inc)]:
                assert np.abs(pred.sum(axis)-target).sum() < 1e-7*y.sum()
            record(name,'with_controls',pred,y,b)
    scores = pd.DataFrame(rows)
    scores.to_csv(Path(__file__).with_suffix('.csv'),index=False)
    print(scores.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
