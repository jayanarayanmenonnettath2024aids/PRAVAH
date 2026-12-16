"""Annual rail validation. Target-year controls are supplied for reconstruction only."""
import json
import numpy as np
import pandas as pd
from ..data import rail_history as history, dgcis
from ..models import distribution as D
from ..paths import OUTPUTS
from .rail_recovery import margins


def reconstruct(prior, pair, out, inc):
    """95% previous pattern + 5% flat-seed IPF. No target cells used as features."""
    def balance(seed):
        result, info = D.furness_3d(seed, pair, out, inc, iters=30000)
        checks = [np.abs(result.sum(axis)-control).sum() for axis,control in [(2,pair),(1,out),(0,inc)]]
        if max(checks) > 1e-7*pair.sum() or not np.isfinite(result).all():
            raise ValueError(f'Failed rail margin check {checks}')
        return result, info
    flat = np.ones_like(prior, dtype=float)*D.offdiag_mask(len(prior))[:,:,None]
    baseline, _ = balance(flat)
    if prior.sum() <= 0:
        return baseline, baseline, {'history':False}
    seed = .95 * prior * (pair.sum()/prior.sum()) + .05 * baseline
    estimate, info = balance(seed)
    return baseline, estimate, info


def main():
    inputs, scores, detail = {}, [], []
    data = {}
    for fy in history.YEARS:
        data[fy], inputs[fy] = history.load(fy)
    for past, current in zip(history.YEARS,history.YEARS[1:]):
        a,b = data[past],data[current]
        states = sorted(set(a.orig)|set(a.dest)|set(b.orig)|set(b.dest))
        chapters = sorted(set(a.chapter)|set(b.chapter))
        old = margins(dgcis.to_cube(a,'tonnes',states,chapters)[0])[0]
        y,pair,out,inc,_ = margins(dgcis.to_cube(b,'tonnes',states,chapters)[0])
        baseline, estimate, info = reconstruct(old,pair,out,inc)
        new = (old == 0) & (y > 0)
        scores.append(dict(fy=current, prior=past, interstate_Mt=y.sum()/1e6,
                           persistence=D.cpc(old,y), margins_only=D.cpc(baseline,y),
                           historical_ipf=D.cpc(estimate,y), new_volume_share=y[new].sum()/y.sum(),
                           new_cell_recovered_fraction=np.minimum(estimate[new],y[new]).sum()/y[new].sum(),
                           vanished_prior_Mt=old[y==0].sum()/1e6, **info))
        for k,ch in enumerate(chapters):
            if y[:,:,k].sum():
                detail.append(dict(fy=current,chapter=ch,tonnes=y[:,:,k].sum(),
                                   persistence=D.cpc(old[:,:,k],y[:,:,k]),historical_ipf=D.cpc(estimate[:,:,k],y[:,:,k])))
    OUTPUTS.mkdir(exist_ok=True)
    result = dict(inputs=inputs, results=scores,
                  scope="Interstate rail tonnes. Only persistence is unconditional. IPF uses target-year state-pair and state-by-chapter controls.")
    (OUTPUTS/'rail_history.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame(detail).to_csv(OUTPUTS/'rail_history_chapters.csv',index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == '__main__':
    main()
