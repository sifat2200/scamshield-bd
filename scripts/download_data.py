"""Download the open datasets from Mendeley Data into data/raw/.

    python scripts/download_data.py              # Financial scams + BTTC
    python scripts/download_data.py --banglabarta # also BanglaBarta (open alternative to the IEEE file)

The IEEE DataPort file (bangla_smish.csv) needs an IEEE account, so download it
by hand from https://ieee-dataport.org/node/13524 and put it in data/raw/bangla_smish/.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# dataset id, version, target folder, file names to keep (empty = all)
DATASETS = {
    "financial_scams": ("znsk27yk3h", 2, "data/raw/financial_scams", []),
    "bttc": ("5wrm959d6f", 1, "data/raw/bttc", ["BTTC.csv", "Readme.txt"]),
    "banglabarta": ("jfkfbw3gzh", 3, "data/raw/bangla_smish", []),
}
API = "https://data.mendeley.com/public-api/datasets/{id}/files?folder_id=root&version={v}"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "scamshield-bd/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_files(ds_id: str, version: int) -> list[dict]:
    data = json.loads(_get(API.format(id=ds_id, v=version)))
    files = []
    for f in data:
        url = (f.get("content_details") or {}).get("download_url") or f.get("download_url")
        files.append({"name": f.get("filename"), "url": url, "size": f.get("size")})
    return files


def download(name: str, force: bool = False) -> None:
    ds_id, version, folder, keep = DATASETS[name]
    out_dir = ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in list_files(ds_id, version):
        if keep and f["name"] not in keep:
            continue
        if not f["url"]:
            print(f"  ! no download link for {f['name']}")
            continue
        target = out_dir / f["name"]
        if target.exists() and not force:
            print(f"  = {target.relative_to(ROOT)} already there")
            continue
        target.write_bytes(_get(f["url"]))
        print(f"  + {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banglabarta", action="store_true",
                    help="Also fetch BanglaBarta into data/raw/bangla_smish (use it OR the IEEE file, not both)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    names = ["financial_scams", "bttc"] + (["banglabarta"] if args.banglabarta else [])
    for n in names:
        print(f"{n}:")
        try:
            download(n, args.force)
        except Exception as e:  # network or API change
            print(f"  ! failed: {e}\n    Download it by hand from https://data.mendeley.com/datasets/{DATASETS[n][0]}")
    if not any((ROOT / "data/raw/bangla_smish").glob("*.csv")):
        print("\nbangla_smish: download bangla_smish.csv from https://ieee-dataport.org/node/13524 "
              "(IEEE login needed) into data/raw/bangla_smish/")
    sys.exit(0)


if __name__ == "__main__":
    main()
