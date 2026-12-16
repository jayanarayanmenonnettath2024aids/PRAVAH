"""Write data/MANIFEST.csv from outputs/evidence_full.json (raw_sha256).

Only URLs recorded in the team's provenance notes are filled in; everything else is marked
'manual' with the publisher, because a guessed URL is worse than none.
Run from the pravah directory:  python scripts/build_manifest.py
"""
import csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ev = json.loads((ROOT / "outputs" / "evidence_full.json").read_text(encoding="utf-8"))

DIRECT = {
    "osm/india-261210.osm.pbf": "https://download.geofabrik.de/asia/india/india-261210.osm.pbf",
    "stations/geonames_IN.zip": "https://download.geonames.org/export/dump/IN.zip",
    "stations/geonames_admin1.txt": "https://download.geonames.org/export/dump/admin1CodesASCII.txt",
    "stations/datameet_stations.json": "https://raw.githubusercontent.com/datameet/railways/master/stations.json",
    "icd/jnpa_icd_codes_2024-12-03.pdf": "https://www.jnport.gov.in/uploads/content_manager/ICD_Common_codes_updated_03_12_2024.pdf",
    "team_2026-12/A10_zones_networks/ICEGATE_Live_Locations_ICD_Ports.pdf": "https://www.icegate.gov.in/sites/default/files/2022-12/ICEGATE%202.0%20live%20locations%20B1234.pdf",
    "team_2026-12/A10_zones_networks/JICA_Western_DFC_Report.pdf": "https://openjicareport.jica.go.jp/pdf/12067773_03.pdf",
    "dgcis_eway/eway_2023-24_report.pdf": "https://www.dgciskol.gov.in/s3fs-public/documents/document-repo/India%E2%80%99s%20Internal%20MovementsFlows%20of%20Goods%20as%20per%20E-way%20Bills%2C%202023-24.pdf?fid=1710",
}
NOTES = {
    "covariates/kontur_population_IN_20231101.gpkg": "gzip at https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_IN_20231101.gpkg.gz; decompress",
    "team_2026-12/A10_zones_networks/LGD_india_local_government_directory.zip": "https://codeload.github.com/planemad/india-local-government-directory/zip/main (moving target; hash may differ)",
    "covariates/gppd.csv": "WRI Global Power Plant Database, https://github.com/wri/global-power-plant-database",
}
PUBLISHER = {
    "cea_coal_daily": ("Central Electricity Authority", "website terms"),
    "coal": ("Ministry of Coal", "website terms"),
    "covariates": ("OSM / Kontur / WRI GPPD", "ODbL 1.0 / CC BY 4.0"),
    "dgcis_eway": ("DGCI&S", "website terms"),
    "dgcis_rail_river_air": ("DGCI&S", "website terms"),
    "geoboundaries": ("geoBoundaries", "CC BY 4.0"),
    "gst_ewb": ("GSTN e-way bill system", "website terms"),
    "icd": ("JNPA", "website terms"),
    "ihmcl": ("IHMCL / NPCI NETC", "website terms"),
    "iwai": ("IWAI", "website terms"),
    "ldb": ("NLDSL Logistics Data Bank", "website terms"),
    "mopsw": ("Ministry of Ports, Shipping and Waterways", "website terms"),
    "npci": ("NPCI NETC", "website terms"),
    "osm": ("OpenStreetMap contributors (Geofabrik / Overpass)", "ODbL 1.0"),
    "pmgsy": ("PMGSY / NRIDA", "website terms"),
    "stations": ("datameet / GeoNames / OSM", "see source; GeoNames CC BY 4.0, OSM ODbL 1.0"),
    "team_2026-12": ("various (see PROVENANCE.md in folder)", "website terms"),
    "worldbank": ("World Bank", "CC BY 3.0 IGO"),
}
CEA = re.compile(r"cea_coal_daily/dailyCoal1-(\d{4})-(\d{2})-(\d{2})\.pdf$")

rows = []
for path, sha in sorted(ev["raw_sha256"].items()):
    top = path.split("/")[0] if "/" in path else ""
    pub, lic = PUBLISHER.get(top, ("team provenance note", "n/a"))
    url, access, note = DIRECT.get(path, ""), "", NOTES.get(path, "")
    m = CEA.match(path)
    if m:
        y, mo, d = m.groups()
        url = f"https://npp.gov.in/public-reports/cea/daily/fuel/{d}-{mo}-{y}/dailyCoal1-{y}-{mo}-{d}.pdf"
    access = "direct" if url else "manual"
    rows.append({"path": f"raw/{path}", "sha256": sha, "publisher": pub, "licence_or_terms": lic,
                 "access": access, "url": url, "notes": note})

out = ROOT.parent / "data" / "MANIFEST.csv"
copy = ROOT / "data" / "MANIFEST.csv"
for target in (out, copy):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
n_direct = sum(r["access"] == "direct" for r in rows)
print(f"{len(rows)} files, {n_direct} with a direct URL, {len(rows)-n_direct} manual -> {copy}")
