"""Fit the six graph heads from the published feature releases, then export their probabilities."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/ogbn_arxiv")
    p.add_argument("--features", type=Path, default=HERE / "data")
    p.add_argument("--authors", type=Path, default=ROOT / "upstream/paper_author.npz")
    p.add_argument("--work", type=Path, default=ROOT / "runs/graph_fits")
    p.add_argument("--output", type=Path, default=ROOT / "runs/rebuilt_upstream")
    args = p.parse_args()
    if not args.authors.is_file():
        p.error("Missing paper_author.npz. Supply --authors or use the included author incidence matrix.")
    # Check the inputs once, before the six potentially expensive CUDA fits.
    hashes = {}
    for meta in sorted((ROOT / "results/teachers").glob("*.json")):
        hashes.update(json.loads(meta.read_text(encoding="utf8"))["frozen_features_sha256"])
    if len(hashes) != 11:
        raise ValueError("Expected four text embeddings, six TAPE outputs and one candidate file")
    for name, expected in hashes.items():
        with (args.features / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Feature checksum mismatch: {name}")
    base = [sys.executable, str(HERE / "revgat_views.py"), "--data", str(args.data),
            "--tape-data", str(args.features), "--ranks", str(args.features / "simteg_gpt_candidates.csv"),
            "--output", str(args.work), "--patience", "0", "--seeds", "0", "1", "2"]
    e5 = str(args.features / "simteg_e5.pt")
    other = [str(args.features / f"{name}.pt") for name in ("original_roberta", "tape_e5", "tape_roberta")]
    subprocess.run(base + ["--view", "compact_four_tape", "--embeddings", e5, *other], check=True)
    subprocess.run(base + ["--view", "compact_e5_tape_kd", "--kd-teacher", "revgat_compact_four_tape_h128",
                           "--embeddings", e5], check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for tag, name in (("four_view", "compact_four_tape"), ("compact", "compact_e5_tape_kd")):
        for seed in range(3):
            with np.load(args.work / f"revgat_{name}_h128_s{seed}.npz", allow_pickle=False) as trained:
                np.savez_compressed(args.output / f"{tag}_s{seed}.npz", prob=trained["prob"])
    dest = args.output / "paper_author.npz"
    if args.authors.resolve() != dest.resolve():
        shutil.copyfile(args.authors, dest)


if __name__ == "__main__":
    main()
