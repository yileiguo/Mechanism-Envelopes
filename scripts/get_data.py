"""Download selected official datasets or weights and verify the archived SHA-256."""
import argparse
import csv
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(path, record):
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == record["sha256"]


def acquire(record, verify):
    target = ROOT / record["path"]
    if check(target, record):
        print(f"Verified {record['path']}")
        return
    if target.exists() or verify:
        raise ValueError(f"Missing or mismatched file: {record['path']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    with urllib.request.urlopen(record["url"], timeout=90) as source, temporary.open("xb") as dest:
        shutil.copyfileobj(source, dest, length=8 << 20)
    if not check(temporary, record):
        raise ValueError(f"Downloaded bytes did not match; inspect {temporary}")
    temporary.replace(target)
    print(f"Verified {record['path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("mpi3d", "smallnorb", "weights"))
    parser.add_argument("--verify", action="store_true", help="Only check local files")
    args = parser.parse_args()
    with (ROOT / "data/EXTERNAL_ASSETS.csv").open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            if record["group"] == args.group:
                acquire(record, args.verify)
