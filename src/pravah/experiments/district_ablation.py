"""Paired geographic CV of candidate district share models. No production output overwritten."""
import numpy as np
import pandas as pd
from . import rail_district_test as R
from ..paths import OUTPUTS


def evaluate(original=False):
    z,T,P,sid,D,_,cov,groups,info = R.load(original)
    raw = cov[info['features']].values.astype(float)
    rows = []
    ones = np.ones(len(z))
    def norm(x):
        return R.shares(x+1e-6,sid,P.shape[1])
    base = np.column_stack([norm(x) for x in raw.T]+[norm(ones)])
    # Compare concave/convex proxies and transfers towards plausible rail-served districts.
    rail = (cov.rail_stations+cov.osm_sidings+cov.osm_spurs+cov.goods_yards).values
    access = (rail>0).astype(float)
    variants = {'mixture':base,
                'powers':np.column_stack([base]+[norm(x**q) for x in raw.T for q in [.5,2]]),
                'rail_access':np.column_stack([norm(x*access) for x in raw.T]+[norm(access)]),
                'rail_intensity':np.column_stack([norm(x*np.sqrt(1+rail)) for x in raw.T]+[norm(ones)])}
    index = np.arange(P.shape[1])
    for seed in range(5):
        split = np.random.default_rng(seed).permutation(index%5)[sid]
        for name,X in variants.items():
            yhat = np.zeros_like(T)
            for fold in range(5):
                tr = split!=fold
                idx = np.flatnonzero(tr)
                # Restrict calculations to train pairs for distance selection.
                for g,y in enumerate(T):
                    fit = y[np.ix_(idx,idx)]
                    marg = R.training_flows(y,tr)
                    a,b = [X @ R.fit_mixture(marg.sum(axis),X,idx) for axis in (1,0)]
                    def score(gamma):
                        pred = R.disaggregate(fit,a[idx],b[idx],P[idx],D[np.ix_(idx,idx)],gamma)
                        return R.cpc(pred,fit)
                    gamma = max([0,.25,.5,1,2,4], key=score) if fit.sum() else 0
                    yhat[g,~tr] = R.disaggregate(y,a,b,P,D,gamma)[~tr]
            if not np.allclose(P.T@yhat@P,P.T@T@P):
                raise ValueError("Nonconserving estimator")
            row = dict(seed=seed, model=name, original=original, cpc=R.cpc(yhat,T),
                       **{k:R.cpc(yhat[i],T[i]) for i,k in enumerate(groups)})
            print(seed,name,row['cpc'],flush=True)
            rows.append(row)
    return rows


if __name__=='__main__':
    result = pd.DataFrame(evaluate()+evaluate(original=True))
    result.to_csv(OUTPUTS/'district_ablation.csv',index=False)
    print(result.groupby(['original','model']).cpc.mean())
