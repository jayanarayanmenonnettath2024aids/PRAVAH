"""E12: one scenario vs a reference case on real base-year flows: Western DFC speed-up.

Corridor: Gujarat, Maharashtra  <->  Delhi, Haryana, Uttar Pradesh, Punjab, Rajasthan
(both directions; the Western DFC runs JNPT/Mundra -> Dadri).

Reference (observed base year):
  rail tonnes by state pair : DGCI&S Table V, FY 2023-24 (real)
  road value by state pair  : DGCI&S e-way bill road table, FY 2023-24 (real, inter-state)
Scenario: DFC lowers rail generalised cost on these pairs by delta.
Mode split: incremental (pivot) binary logit on the observed base shares,
  s_rail' = s e^{dU} / (s e^{dU} + 1 - s),  dU = eta * -ln(1 - delta).
All parameters that are not published are drawn in a Monte Carlo and labelled [A]:
  road value density  v  ~ log-uniform INR 25,000 - 200,000 per tonne      [A]
  rail cost cut       delta ~ U(0.10, 0.25)   (DFC speeds roughly double, World Bank) [A]
  logit scale         eta ~ U(0.5, 1.5)                                     [A]
  truck payload       ~ U(15, 25) t                                         [A]
  road/rail CO2 per tonne-km ratio r ~ U(4, 7) (TERI ~4x; AITD energy 4-7x) [I]
Outputs P5/P50/P95 of: diverted road tonnes, truck trips avoided, rail share,
road tonne-km avoided, corridor freight CO2 change (%). Absolute CO2 is not reported:
no verified absolute g/tkm factor yet.

Run: uv run python -m pravah.experiments.scenario_wdfc
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import rail_history
from ..paths import OUTPUTS
from ..zones import distance_matrix
from .ledger_audit import year

WEST = ["GUJARAT", "MAHARASHTRA"]
NORTH = ["DELHI", "HARYANA", "UTTAR PRADESH", "PUNJAB", "RAJASTHAN"]


def base():
    rail = rail_history.load("2023-24")[0].groupby(["orig", "dest"]).tonnes.sum()
    _, road = year("2023-24")
    road = road.set_index(["orig", "dest"]).value_cr
    pairs = [(a, b) for a in WEST for b in NORTH] + [(b, a) for a in WEST for b in NORTH]
    states = WEST + NORTH
    D = distance_matrix(states)
    rows = []
    for a, b in pairs:
        rows.append(dict(orig=a, dest=b, rail_t=float(rail.get((a, b), 0.0)),
                         road_cr=float(road.get((a, b), 0.0)),
                         km=float(D[states.index(a), states.index(b)])))
    return pd.DataFrame(rows)


def sample(B, draws=4000, seed=0):
    """Common random numbers for every intervention and state pair."""
    rng = np.random.default_rng(seed)
    v = np.exp(rng.uniform(np.log(25_000), np.log(200_000), draws))       # INR / t
    delta = rng.uniform(0.10, 0.25, draws)
    eta = rng.uniform(0.5, 1.5, draws)
    payload = rng.uniform(15, 25, draws)
    r = rng.uniform(4, 7, draws)

    road_t = B.road_cr.values[None, :] * 1e7 / v[:, None]                  # [draws, pairs]
    rail_t = np.broadcast_to(B.rail_t.values, road_t.shape)
    return road_t, rail_t, delta, eta, payload, r, v


def diverted(road_t, rail_t, delta, eta, eligible=1., capacity_mt=None):
    """Eligible fraction of the contestable market, shared rail capacity across pairs."""
    delta = np.asarray(delta)
    if (not 0 <= eligible <= 1 or not np.all((delta>=0)&(delta<1))
            or (capacity_mt is not None and (capacity_mt < 0 or not np.isfinite(capacity_mt)))):
        raise ValueError("Invalid cost reduction, eligibility or capacity")
    s0 = rail_t / np.maximum(rail_t + road_t, 1)
    # Algebraic logit difference avoids cancellation and yields exact zero at zero shock.
    change = np.expm1(eta * -np.log1p(-delta))[:, None]
    shift = eligible * road_t * (s0 * change / (1 + s0 * change))
    if capacity_mt is not None:
        shift *= np.minimum(1,capacity_mt*1e6 / np.maximum(shift.sum(1,keepdims=True),1e-12))
    return shift


def main(draws=4000, seed=0):
    B = base()
    road_t,rail_t,delta,eta,payload,r,v = sample(B,draws,seed)
    div = diverted(road_t,rail_t,delta,eta)
    km = B.km.values[None, :]
    road_tkm0 = (road_t * km).sum(1)
    rail_tkm0 = (rail_t * km).sum(1)
    div_tkm = (div * km).sum(1)
    # CO2 in road-tonne-km equivalents: road 1, rail 1/r
    co2_ref = road_tkm0 + rail_tkm0 / r[:, None].ravel()
    co2_scn = (road_tkm0 - div_tkm) + (rail_tkm0 + div_tkm) / r
    tot = rail_t.sum(1) + road_t.sum(1)

    def q(x):
        return [float(np.percentile(x, p)) for p in (5, 50, 95)]

    res = dict(
        year="2023-24", scope="Illustrative potential. Eligibility 100%, no capacity constraint.",
        draws=draws, seed=seed, cost_reduction_range=[.10,.25],
        corridor_pairs=len(B), base_rail_Mt=float(B.rail_t.sum() / 1e6), base_road_value_lakh_cr=float(B.road_cr.sum() / 1e5),
        rail_share_tonnes_ref=q(rail_t.sum(1) / tot), rail_share_tonnes_scn=q((rail_t.sum(1) + div.sum(1)) / tot),
        diverted_Mt_per_yr=q(div.sum(1) / 1e6), truck_trips_avoided_lakh_per_yr=q(div.sum(1) / payload / 1e5),
        road_tkm_avoided_bn=q(div_tkm / 1e9), corridor_co2_change_pct=q((co2_scn / co2_ref - 1) * 100),
        drivers_spearman={k: float(pd.Series(x).corr(pd.Series(div.sum(1)), method="spearman"))
                          for k, x in dict(value_density=v, rail_cost_cut=delta, logit_scale=eta).items()},
    )
    OUTPUTS.mkdir(exist_ok=True)
    B.to_csv(OUTPUTS / "scenario_wdfc_base.csv", index=False)
    json.dump(res, open(OUTPUTS / "scenario_wdfc.json", "w"), indent=1)
    print(B.round(0).to_string(index=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
