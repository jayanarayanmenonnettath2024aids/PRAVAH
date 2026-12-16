"""Apply cited facility-level district assignments only to unresolved station keys."""
import pandas as pd
from ..paths import RAW, DERIVED
from ..zones import DGCIS_TO_GB

KEYS = ['code', 'state']


def enrich(geo, entries, districts):
    if entries.duplicated(KEYS).any():
        raise ValueError('Duplicate siding assignment')
    updated = geo.copy()
    for row in entries.itertuples(index=False):
        key = (updated.code == row.code) & (updated.state == row.state)
        if not key.any() or not updated.loc[key,'name'].str.contains(row.check,regex=False,case=False).all():
            raise ValueError(f'Unknown siding or identity changed for {row.code}')
        if row.district not in districts or row.district.split('|')[1] != DGCIS_TO_GB.get(row.state):
            raise ValueError(f'Invalid district for {row.code}')
        if not row.source.startswith('https://') or not row.evidence:
            raise ValueError(f'Missing evidence for {row.code}')
        existing = updated.loc[key,'district'].dropna()
        if (existing != row.district).any():
            raise ValueError(f'Conflicting district for {row.code}')
        missing = key & updated.district.isna()
        if updated.loc[missing,'state_conflict'].any():
            raise ValueError(f'Conflicting state for {row.code}')
        updated.loc[missing,['district','gb_state','src','match_token']] = [
            row.district, row.district.split('|')[1], 'facility_review', row.code]
    return updated


def mapping(original=False):
    geo = pd.read_csv(DERIVED / "rail_station_geo.csv")
    if original:
        geo = geo[geo.src != "facility_review"]
    geo = geo.dropna(subset=["district"])
    if (geo.groupby(KEYS).district.nunique() > 1).any():
        raise ValueError("Conflicting station locations")
    return geo.drop_duplicates(KEYS).set_index(KEYS).district


def apply_review(geo, zones):
    entries = pd.read_csv(RAW / 'stations/siding_districts_2026-12.csv', keep_default_na=False)
    return enrich(geo, entries, set(zones.did))
