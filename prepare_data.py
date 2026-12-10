"""Fetch missing Stanford data with --restore and verify the local file hashes."""
import argparse
import csv
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRAPH_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
TEXT_URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true",
                        help="Download missing data; existing files are verified in place")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    args = parser.parse_args()
    with (HERE / "records/files_sha256.csv").open(encoding="utf8", newline="") as stream:
        expected = {row["path"][5:]: row["sha256"] for row in csv.DictReader(stream)
                    if row["path"].startswith("data/")}
    missing = [name for name in expected if not (args.data_dir / name).is_file()]
    if missing and args.restore:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.data_dir) as tmp:
            scratch = Path(tmp)
            members = [name for name in missing if name.startswith("ogbn_arxiv/")]
            if members:
                zpath, _ = urllib.request.urlretrieve(GRAPH_URL, scratch / "download.zip")
                with zipfile.ZipFile(zpath) as zf:
                    for name in members:
                        suffix = name.split("/", 1)[1]
                        matches = [p for p in zf.namelist() if p.endswith("/" + suffix) or p == suffix]
                        if len(matches) != 1:
                            raise ValueError(f"Expected one ZIP member for {suffix}")
                        with zf.open(matches[0]) as src, (scratch / Path(name).name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
            if "titleabs.tsv.gz" in missing:
                urllib.request.urlretrieve(TEXT_URL, scratch / "titleabs.tsv.gz")
            for name in missing:
                source = scratch / Path(name).name
                if digest(source) != expected[name]:
                    raise ValueError(f"Downloaded file differs from the frozen data: {name}")
                dest = args.data_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                source.replace(dest)
    for name, checksum in expected.items():
        path = args.data_dir / name
        if not path.exists():
            raise SystemExit(f"Missing {name}; run prepare_data.py --restore")
        if digest(path) != checksum:
            raise SystemExit(f"SHA-256 mismatch for {name}")
    print(f"Verified {len(expected)} input files.")


if __name__ == "__main__":
    main()
