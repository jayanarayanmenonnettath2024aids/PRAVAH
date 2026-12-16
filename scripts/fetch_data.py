"""Check ../data/raw against data/MANIFEST.csv and download what has a direct URL.

  python scripts/fetch_data.py            # verify + download missing direct files
  python scripts/fetch_data.py --check    # verify only, no network

Files marked 'manual' must be downloaded from the publisher (see the publisher and notes
columns) and placed at the listed path. Every file is checked against its SHA-256.
Exit code is 0 only when every manifest file is present with the right hash.
"""
import argparse, csv, hashlib, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only, no downloads")
    ap.add_argument("--data", default=str(DATA), help="data directory (default ../data)")
    a = ap.parse_args()
    data = Path(a.data)
    rows = list(csv.DictReader((ROOT / "data" / "MANIFEST.csv").open(encoding="utf-8")))
    ok, bad, missing_manual, fetched, failed = 0, [], [], 0, []
    for r in rows:
        p = data / r["path"]
        if not p.exists() and r["access"] == "direct" and not a.check:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(r["url"], headers={"User-Agent": "pravah-fetch/0.1"})
                with urllib.request.urlopen(req, timeout=120) as resp, p.open("wb") as f:
                    f.write(resp.read())
                fetched += 1
                time.sleep(1)  # be polite to public servers
            except Exception as e:  # keep going; report at the end
                failed.append((r["path"], str(e)[:80]))
                if p.exists():
                    p.unlink()
        if not p.exists():
            (missing_manual if r["access"] == "manual" else failed).append((r["path"], r["publisher"]))
            continue
        if sha256(p) == r["sha256"]:
            ok += 1
        else:
            bad.append(r["path"])
    print(f"manifest files: {len(rows)} | verified: {ok} | downloaded now: {fetched}")
    print(f"hash mismatch: {len(bad)} | missing (manual): {len(missing_manual)} | missing/failed (direct): {len(failed)}")
    for label, items in (("MISMATCH", bad), ("MANUAL", missing_manual), ("FAILED", failed)):
        for it in items[:20]:
            print(f"  {label}: {it}")
        if len(items) > 20:
            print(f"  ... {len(items) - 20} more {label.lower()}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
