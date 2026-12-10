"""Score ten frozen ogbn-arxiv runs with the OGB node-property evaluator."""
import argparse
import csv
from pathlib import Path

import numpy as np
import ogb
import pandas as pd
import torch
from ogb.nodeproppred import Evaluator


HERE = Path(__file__).resolve().parent
NODES = 169_343
SEEDS = range(10)


def read_column(path):
    frame = pd.read_csv(path, header=None, dtype=np.int64)
    if frame.shape[1] != 1:
        raise ValueError(f"Expected one integer column in {path}")
    return frame.to_numpy()[:, 0]


def official_data(root):
    labels = read_column(root / "raw/node-label.csv.gz")
    years = read_column(root / "raw/node_year.csv.gz")
    if labels.shape != (NODES,) or years.shape != (NODES,) or not np.all((0 <= labels) & (labels < 40)):
        raise ValueError("Expected 169,343 official ogbn-arxiv nodes and class IDs 0–39")
    split = {}
    for name, mask, count in (
        ("train", years <= 2017, 90_941),
        ("valid", years == 2018, 29_799),
        ("test", years >= 2019, 48_603),
    ):
        ids = read_column(root / "split" / "time" / f"{name}.csv.gz")
        if len(ids) != count or not np.array_equal(np.sort(ids), np.flatnonzero(mask)):
            raise ValueError(f"{name} IDs do not match all {count} nodes in its official time period")
        split[name] = ids
    return labels, split


def predictions(args):
    if args.runs:
        rows = []
        for seed in SEEDS:
            with np.load(args.runs / f"student_s{seed}.npz", allow_pickle=False) as item:
                rows.append(item["pred"])
        matrix = np.stack(rows)
    else:
        with np.load(args.predictions, allow_pickle=False) as item:
            matrix = item["student"]
    if (matrix.shape != (10, NODES) or not np.issubdtype(matrix.dtype, np.integer)
            or matrix.min() < 0 or matrix.max() >= 40):
        raise ValueError("Expected ten rows (seeds 0–9) of integer class IDs in official OGB node order")
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/ogbn_arxiv",
                        help="Extracted ogbn-arxiv directory containing raw/ and split/time/")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--predictions", type=Path, default=HERE / "records/predictions_10seeds.npz",
                        help="Published archive with a (10,169343) array named student")
    source.add_argument("--runs", type=Path,
                        help="Score freshly trained student_s0.npz through student_s9.npz")
    parser.add_argument("--output", type=Path, default=HERE / "runs/official_evaluator.csv")
    args = parser.parse_args()
    labels, split = official_data(args.data)
    pred = predictions(args)
    evaluator = Evaluator(name="ogbn-arxiv")
    scores = []
    for seed in SEEDS:
        row = []
        for name in ("valid", "test"):
            ids = split[name]
            values = {"y_true": labels[ids, None], "y_pred": pred[seed, ids, None]}
            row.append(evaluator.eval(values)["acc"])
        scores.append(row)

    scores = torch.tensor(scores, dtype=torch.float64)
    mean = scores.mean(dim=0).tolist()
    sd = scores.std(dim=0, unbiased=True).tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["statistic", "seed", "valid_acc", "test_acc"])
        for seed, values in zip(SEEDS, scores.tolist()):
            writer.writerow(["run", seed, *values])
        writer.writerow(["mean", "", *mean])
        writer.writerow(["sample_sd", "", *sd])
    print(f"OGB {ogb.__version__}; ogbn-arxiv; seeds 0..9; accuracy on the 0–1 scale")
    print(f"Valid: {mean[0]:.8f} +/- {sd[0]:.8f}")
    print(f"Test:  {mean[1]:.8f} +/- {sd[1]:.8f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
