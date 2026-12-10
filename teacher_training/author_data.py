"""Match arXiv titles and bylines to OGB nodes. Only these two columns are decoded."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp


HERE = Path(__file__).resolve().parent
REV = "35d1d5bda841526d7a0ec6e886cec5d64ec80680"
HASHES = (
    "8bd0566abee45c40c64067551a78f943f0f7a1a26c1e8587105c96ca10df43fc",
    "378d19acc23bff96e2f64544bbb4cd6b68d8645ff785731262ff27621fc94b22",
    "e1e3c5361e8e191e7447262568d407881fcd5862e37ecb7f17c8b3d33db366db",
    "29796bc3936b666acab70c658d60593bf88605a998a5f819ed2a52619fcb4d1c",
    "bc1a997a6fe832e298a9a03d14b24827796bdb7731d2a84adc9fde9ef8f23ba6",
    "f761ac6fda7c550de8a205a9bdd452bcd1e8ddb95278974b841db6cb7caa4495",
    "745491c3a2b73700215c0705bdb35b988fca716f4c7966d112dc50feb2094340",
    "0e1ddef7179991253c2097ec32fd1b1b0602cdd169ffea5303b895f63e42d1e7",
)


def canonical(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return re.sub(r"[\W_]+", "", "".join(c for c in text if not unicodedata.combining(c)))


def titles(path, root):
    mapping = pd.read_csv(root / "mapping/nodeidx2paperid.csv.gz")
    lookup = dict(zip(mapping["paper id"], mapping["node idx"]))
    result = {}
    with tarfile.open(path, "r:gz") as tar:
        member = next(iter(tar))
        assert member.name == "titleabs.tsv"
        for row in io.TextIOWrapper(tar.extractfile(member), encoding="utf-8"):
            paper_id, title, _ = row.split("\t", 2)
            node = lookup.get(int(paper_id))
            if node is not None:
                key = canonical(title)
                # Reject short titles and ambiguous titles on either side of the join.
                if len(key) >= 15:
                    result[key] = -1 if key in result else node
    return {k: v for k, v in result.items() if v >= 0}


def download(i, cache, host):
    name = f"train-{i:05d}-of-00008.parquet"
    path = cache / name
    if not path.exists():
        partial = path.with_suffix(".part")
        url = f"{host}/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/{REV}/data/{name}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20",
                        "--max-time", "1600", "-C", "-", "-o", str(partial), url], check=True)
        partial.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[i]:
            raise ValueError(f"Hash mismatch: {path}")
    print(f"Verified {name}", flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--titles", type=Path, default=HERE.parent / "titleabs.tsv.gz")
    p.add_argument("--host", default="https://huggingface.co")
    p.add_argument("--output", type=Path, default=HERE / "data")
    args = p.parse_args()
    cache = args.output / "metadata_cache"
    cache.mkdir(parents=True, exist_ok=True)
    wanted = titles(args.titles, args.data)
    matches, seen = {}, Counter()
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(download, i, cache, args.host) for i in range(len(HASHES))]
        for job in jobs:
            path = job.result()
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["title", "authors_parsed"]):
                for title, byline in zip(*[col.to_pylist() for col in batch.columns]):
                    node = wanted.get(canonical(title))
                    if node is None:
                        continue
                    seen[node] += 1
                    author_keys = set()
                    for parts in byline or []:
                        if not parts or len(parts) < 2:
                            continue
                        family, given = canonical(parts[0]), canonical(parts[1])
                        if family and given:
                            author_keys.add((family, given))
                    matches[node] = author_keys
            print(f"{path.name}: {len(matches)} matched titles so far", flush=True)
    row, col, index = [], [], {}
    for node, byline in sorted(matches.items()):
        if seen[node] == 1:
            for key in sorted(byline):
                row.append(node)
                col.append(index.setdefault(key, len(index)))
    authors = sp.csr_matrix((np.ones(len(row), np.float32), (row, col)), shape=(169343, len(index)))
    sp.save_npz(args.output / "paper_author.npz", authors)
    meta = dict(repo="librarian-bots/arxiv-metadata-snapshot", revision=REV, sha256=list(HASHES),
                columns=["title", "authors_parsed"], matched_titles=len(matches),
                ambiguous_source_titles=sum(n > 1 for n in seen.values()), unique_author_keys=len(index),
                nodes_with_authors=int(np.count_nonzero(authors.getnnz(axis=1))), edges=authors.nnz)
    (args.output / "paper_author.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
