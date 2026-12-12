"""Download the public mine safety files this project uses.

Run from the project folder:
    python src/download.py            # skips files you already have
    python src/download.py --force    # downloads everything again

Source: US Mine Safety and Health Administration (MSHA) open data,
https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp
The files are refreshed every Friday. The site is down for maintenance from
Friday 10 PM to Saturday 10 AM US Eastern time, which is Saturday 2 PM to
Sunday 2 AM in Melbourne.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import requests

BASE_URL = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/"

# Each zip holds one pipe-delimited text file.
ZIP_FILES = [
    "Accidents.zip",                # every reported injury, illness and accident
    "Violations.zip",               # dangers inspectors found (citations and orders)
    "Inspections.zip",              # every inspection, for inspection effort per mine
    "MinesProdQuarterly.zip",       # hours worked per mine, every three months
    "ContractorProdQuarterly.zip",  # hours worked by contractor companies
    "Mines.zip",                    # mine type, status and location
]

# Field definitions: read these before cleaning anything.
DEFINITION_FILES = [
    "Accidents_Definition_File.txt",
    "violations_Definition_File.txt",
    "MineSProdQuarterly_Definition_File.txt",
]

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (student data project)"}


def fetch(name: str, dest: Path) -> bool:
    """Stream one file to disk. Returns True if it was saved."""
    url = BASE_URL + name
    part = dest.with_name(dest.name + ".part")
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
            if r.status_code != 200:
                print(f"  skipped {name}: the server answered {r.status_code}")
                return False
            size = 0
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    size += len(chunk)
        part.replace(dest)
        print(f"  saved {name} ({size / 1e6:,.1f} MB)")
        return True
    except requests.RequestException as e:
        part.unlink(missing_ok=True)
        print(f"  failed {name}: {e}")
        return False


def unzip(zip_path: Path) -> bool:
    """Extract into data/raw/<zip name>/ so each table has its own folder."""
    out_dir = RAW_DIR / zip_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out_dir)
            names = ", ".join(z.namelist())
    except zipfile.BadZipFile:
        print(f"  {zip_path.name} is not a valid zip (the site may have sent an error page)")
        zip_path.unlink(missing_ok=True)
        return False
    print(f"  unzipped {zip_path.name} -> data/raw/{zip_path.stem}/ ({names})")
    return True


def main(force: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "definitions").mkdir(exist_ok=True)
    failures = []

    print("Data files:")
    for name in ZIP_FILES:
        dest = RAW_DIR / name
        if dest.exists() and not force:
            print(f"  already have {name}")
        elif not fetch(name, dest):
            failures.append(name)
            continue
        already_unzipped = any((RAW_DIR / dest.stem).glob("*.txt"))
        if (force or not already_unzipped) and not unzip(dest):
            failures.append(name)

    print("Definition files:")
    for name in DEFINITION_FILES:
        dest = RAW_DIR / "definitions" / name
        if dest.exists() and not force:
            print(f"  already have {name}")
        elif not fetch(name, dest):
            failures.append(name)

    if failures:
        print("\nNot downloaded:", ", ".join(failures))
        print("Check the site in a browser, then run this script again.")
        return 1
    print("\nAll files downloaded. Next: python src/load.py")
    return 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))
