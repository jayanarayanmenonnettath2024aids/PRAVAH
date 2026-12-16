"""Spatial transfer of toll volume calibration. Split by state, including every zero-load plaza."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from .road_assignment import graph, plaza_counts
from ..data.rail_geo import point_states
from ..models.distribution import cpc
from ..paths import DERIVED, OUTPUTS


def predictors():
    pc = plaza_counts()
    nodes, e, _, _ = graph()
    L = np.load(DERIVED/'road_edge_load_fy2324.npy')
    if len(e) != len(L):
        raise ValueError("Road graph and load sizes differ")
    scale = np.array([np.cos(np.radians(22)),1])*111.2
    xy = nodes[['lon','lat']].values * scale
    mids = (xy[e.a]+xy[e.b])/2
    tree = cKDTree(mids)
    sites = pc[['lon','lat']].values * scale
    dist, nearest = tree.query(sites)
    states = point_states(pc.lon.values,pc.lat.values)
    ok = (dist<=2) & pd.notna(states)
    edges = nearest[ok]
    local = np.array([L[idx].max() for idx in tree.query_ball_point(sites[ok],2)])
    classes = np.eye(3)[e.cls.values[edges]]
    one = np.ones(len(edges))
    designs = dict(mean=one[:,None], road_class=classes, routed=np.c_[one,L[edges]],
                   nearby=np.c_[one, np.sqrt(local)], nearby_class=np.c_[classes,np.sqrt(local)])
    return pc.heavy.values[ok],states[ok],designs


def main():
    y,state,designs = predictors()
    rows = []
    for seed in range(20):
        selected = np.random.default_rng(seed).permutation(np.unique(state))[:round(.3*len(np.unique(state)))]
        test = np.isin(state,selected)
        for name,A in designs.items():
            coef,_ = nnls(A[~test],y[~test])
            pred = A[test]@coef
            rows.append(dict(seed=seed,model=name,states='|'.join(selected),test=int(test.sum()),
                             cpc=cpc(pred,y[test]), wape=np.abs(pred-y[test]).sum()/y[test].sum()))
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS/'plaza_state_splits.csv',index=False)
    pivot = df.pivot(index='seed',columns='model',values='cpc')
    report = df.groupby('model')[['cpc','wape']].median()
    report['median_gain_vs_mean'] = pivot.sub(pivot['mean'],axis=0).median()
    report['wins_vs_mean'] = pivot.gt(pivot['mean'],axis=0).sum()
    result = dict(plazas=len(y),states=len(np.unique(state)),splits=20,
                  scope='Exploratory state holdouts, same fiscal year. Nearby uses peak routed value within 2 km of edge midpoints.',
                  results=report.round(5).to_dict(orient='index'))
    (OUTPUTS/'plaza_validation.json').write_text(json.dumps(result,indent=2))
    print(report.to_string())


if __name__=='__main__':
    main()
