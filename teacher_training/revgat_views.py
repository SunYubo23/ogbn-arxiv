"""Compact, single RevGAT over projected SimTeG representations and TAPE outputs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import revgat
from feature_inputs import rank_features, load_feature, pca


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--embeddings", type=Path, nargs="+", required=True)
    p.add_argument("--tape-data", type=Path, default=here / "data")
    p.add_argument("--ranks", type=Path, default=here / "data" / "simteg_gpt_candidates.csv")
    p.add_argument("--view", required=True)
    p.add_argument("--output", type=Path, default=here / "results")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--eval-interval", type=int, default=5)
    p.add_argument("--kd-teacher", help="prefix for 3 frozen RevGAT teachers in --output")
    p.add_argument("--teacher-dir", type=Path, help="defaults to --output")
    p.add_argument("--save-checkpoint", action="store_true", help="save PCA and the best graph weights")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    start = time.monotonic()
    ids, labels = revgat.read_split_labels(args.data)
    train, valid = [torch.as_tensor(i, device="cuda") for i in ids]
    yt, yv = [torch.as_tensor(i, device="cuda") for i in labels]
    g = revgat.CitationGraph(args.data, "cuda")
    shared, file_hash, pca_coeffs, projections = [], {}, 0, []
    for path in args.embeddings:
        file_hash[path.name] = hash_file(path)
        raw = torch.load(path, weights_only=True, map_location="cpu")
        assert raw.ndim == 2 and len(raw) == 169343
        # pca() fits both its center and 128 axes using training rows only.
        if args.save_checkpoint:
            matrix = raw.float()
            training = matrix[ids[0]]
            center = training.mean(0)
            training -= center
            _, axes = torch.linalg.eigh(training.T @ training)
            axes = axes[:, -128:].contiguous()
            shared.append((matrix - center) @ axes)
            projections.append({"name": path.name, "center": center, "axes": axes})
            del matrix, training
        else:
            shared.append(torch.from_numpy(pca(raw.float().numpy(), ids[0])))
        pca_coeffs += raw.shape[1] * 129
        del raw
    ranks = args.ranks
    shared.append(torch.from_numpy(rank_features(ranks, len(shared[0]))))
    file_hash[ranks.name] = hash_file(ranks)
    shared_seconds = time.monotonic() - start
    teacher = None
    if args.kd_teacher:
        teacher = torch.zeros((169343, 40), device="cuda")
        for teacher_seed in range(3):
            path = (args.teacher_dir or args.output) / f"{args.kd_teacher}_s{teacher_seed}.npz"
            with np.load(path) as saved:
                teacher += torch.from_numpy(saved["logits"]).to(device="cuda", dtype=torch.float32) / 3
    for seed in args.seeds:
        blocks = list(shared)
        seeds_hash = dict(file_hash)
        start = time.monotonic()
        lm_seed = seed % 3
        for branch in ("ta", "explanation"):
            path = args.tape_data / f"tape_{branch}_s{lm_seed}.pred"
            blocks.append(torch.from_numpy(load_feature(path, 40)))
            seeds_hash[path.name] = hash_file(path)
        x = torch.cat(blocks, dim=1).to("cuda")
        input_seconds = time.monotonic() - start
        digest = hashlib.sha256(json.dumps(seeds_hash, sort_keys=True).encode()).hexdigest()
        revgat.run(args, x, g, train, valid, yt, yv, seed, digest, teacher)
        path = args.output / f"revgat_{args.view}_h{args.hidden}_s{seed}.json"
        info = json.loads(path.read_text(encoding="utf8"))
        info.update(frozen_features_sha256=seeds_hash, input_width=x.shape[1],
                    tape_logit_seed=lm_seed, kd_teacher=args.kd_teacher,
                    frozen_pca_coefficients=pca_coeffs,
                    cpu_preprocess_seconds=round(shared_seconds + input_seconds, 2))
        path.write_text(json.dumps(info, indent=2), encoding="utf8")
        if args.save_checkpoint:
            ckpt = path.with_suffix(".pt")
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            saved.update(projections=projections, hashes=seeds_hash, tape_seed=lm_seed,
                         training_ids=torch.from_numpy(ids[0]), training_y=torch.from_numpy(labels[0]),
                         method=info["method"], seed=seed,
                         edge_sha256=hash_file(args.data / "raw/edge.csv.gz"))
            torch.save(saved, ckpt)
        del x


if __name__ == "__main__":
    main()
