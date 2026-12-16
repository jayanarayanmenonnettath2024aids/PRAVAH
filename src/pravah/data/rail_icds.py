"""Rail-served inland container depots (ICDs) and rail CFSs placed in districts, for the E17 container group.

Source: JNPA "Common Codes for ICD Destinations for JN Port" (updated 08.11.2024), public PDF
https://www.jnport.gov.in/uploads/content_manager/ICD_Common_codes_updated_03_12_2024.pdf
(data/raw/icd/). Sections A (ICDs of CONCOR), B (ICDs of other carriers) and C (CFS by rail); section D
(by-road ICDs) is left out. Each row is one operator at one site; several operators share a site.
District placement is by hand from the place name [I]; uncertain ones marked [A] below.
Bias [A]: the list is JNPA's, so ICDs linked to the west coast are complete and east/south ones partial.

Outputs data/derived/rail_icds.csv: did, icd_sites (distinct places), icd_operators (rows).
Run: uv run python -m pravah.data.rail_icds
"""
from __future__ import annotations

import pandas as pd

from ..paths import DERIVED

# (place, number of operator rows in the JNPA list, district id)
ROWS = [
    ("Agra", 1, "Agra|Uttar Pradesh"), ("Ankleshwar", 1, "Bharuch|Gujarat"), ("Dahej", 1, "Bharuch|Gujarat"),
    ("Whitefield", 1, "Bangalore|Karnataka"), ("Devanagonthi", 3, "Bangalore Rural|Karnataka"),  # [A] Hoskote taluk
    ("Rajlu Garhi (Barhi)", 1, "Sonipat|Haryana"), ("Panchi", 1, "Sonipat|Haryana"),
    ("Balli", 1, "South Goa|Goa"), ("Baddi", 1, "Solan|Himachal Pradesh"),
    ("Mahagaon (Boisar)", 1, "Palghar|Maharashtra"),                                          # [A] Tarapur area
    ("Baroda", 1, "Vadodara|Gujarat"), ("Varnama", 1, "Vadodara|Gujarat"),
    ("Bhusaval", 1, "Jalgaon|Maharashtra"), ("Kherwadi", 1, "Jalgaon|Maharashtra"),
    ("Ballabhgarh/Faridabad/Piyala", 7, "Faridabad|Haryana"),
    ("Chinchwad", 1, "Pune|Maharashtra"), ("Dadri", 1, "Gautam Buddha Nagar|Uttar Pradesh"),
    ("Desur", 1, "Belgaum|Karnataka"), ("Daulatabad", 1, "Aurangabad|Maharashtra"),
    ("Dappar", 1, "Sahibzada Ajit Singh Nagar|Punjab"), ("Sanat Nagar", 1, "Hydrabad|Telangana"),
    ("Thimmapur", 3, "Rangareddy|Telangana"),                                                 # [A]
    ("Kanakpura", 1, "Jaipur|Rajasthan"), ("Jattipur/Samalkha", 2, "Panipat|Haryana"),
    ("Bhagat ki Kothi", 1, "Jodhpur|Rajasthan"), ("Kathuwas", 1, "Alwar|Rajasthan"),
    ("Karambeli", 1, "Valsad|Gujarat"), ("Umbergaon", 2, "Valsad|Gujarat"),
    ("Kalamboli", 1, "Raigarh|Maharashtra"), ("Dronagiri/CWC/Navkar Panvel (CFS)", 3, "Raigarh|Maharashtra"),
    ("Kanpur/Panki/Chakeri", 5, "Kanpur Nagar|Uttar Pradesh"),
    ("Kheda/Pithampur", 3, "Dhar|Madhya Pradesh"), ("Khodiyar", 1, "Gandhinagar|Gujarat"),
    ("Ludhiana (Dhandari, Kanech, Sahnewal, Kilaraipur, Chawapail)", 9, "Ludhiana|Punjab"),
    ("Malanpur", 1, "Bhind|Madhya Pradesh"), ("Madhosingh", 1, "Sant Ravidas Nagar (Bhadohi)|Uttar Pradesh"),  # [A]
    ("Pakwara", 1, "Moradabad|Uttar Pradesh"), ("Mandideep", 1, "Raisen|Madhya Pradesh"),
    ("Mulund", 1, "Mumbai Suburban|Maharashtra"), ("Turbhe", 1, "Thane|Maharashtra"),
    ("Mundra", 1, "Kachchh|Gujarat"), ("Pipavav", 1, "Amreli|Gujarat"),
    ("Nagpur/Borkhedi", 4, "Nagpur|Maharashtra"), ("Pantnagar", 1, "Udham Singh Nagar|Uttarakhand"),
    ("Kashipur", 3, "Udham Singh Nagar|Uttarakhand"), ("Raipur/Naya Raipur", 2, "Raipur|Chhattisgarh"),
    ("Rewari/Bawal/Pali", 7, "Rewari|Haryana"), ("Renukoot", 1, "Sonbhadra|Uttar Pradesh"),
    ("Rawta Road", 1, "Kota|Rajasthan"), ("Ratlam", 1, "Ratlam|Madhya Pradesh"),
    ("Sanand/Viramgam/Sachana", 3, "Ahmadabad|Gujarat"), ("Tughlakabad", 1, "South|Delhi"),
    ("Patparganj", 1, "East|Delhi"), ("Visakhapatnam", 1, "Visakhapatnam|Andhra Pradesh"),
    ("Vallarpadam", 1, "Ernakulam|Kerala"), ("Bihta", 1, "Patna|Bihar"),
    ("Loni/Rori Modinagar", 6, "Ghaziabad|Uttar Pradesh"), ("Garhi Harsaru/Patli", 4, "Gurgaon|Haryana"),
    ("Dhannad", 2, "Indore|Madhya Pradesh"), ("Palwal", 1, "Palwal|Haryana"),
    ("Wardha", 3, "Wardha|Maharashtra"), ("Powarkheda", 4, "Hoshangabad|Madhya Pradesh"),
    ("Hazira", 1, "Surat|Gujarat"), ("Dabgram", 1, "Jalpaiguri|West Bengal"),
    ("Balmer Lawrie (CFS)", 1, "Kolkata|West Bengal"),
]


def main():
    cov = DERIVED / "district_covariates.csv"
    known = set(pd.read_csv(cov).did) if cov.exists() else None
    df = pd.DataFrame(ROWS, columns=["place", "operators", "did"])
    out = df.groupby("did").agg(icd_sites=("place", "size"), icd_operators=("operators", "sum")).reset_index()
    out.to_csv(DERIVED / "rail_icds.csv", index=False)
    print(len(df), "places,", df.operators.sum(), "operator rows,", len(out), "districts")
    if known is not None:
        print("unknown district ids:", sorted(set(out.did) - known))


if __name__ == "__main__":
    main()
