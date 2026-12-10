"""Regenerate the frozen student targets from six RevGAT outputs, bylines and OGB text."""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from inputs import CLASSES, NODES, adjacency, documents, labels_for, split

HERE = Path(__file__).resolve().parent


class AuthorCalibration:
    def __init__(self, authors, incoming, train, y):
        self.authors = authors
        self.incoming = incoming
        counts = authors[train].T @ np.eye(CLASSES, dtype=np.float32)[y]
        d = counts.sum(1, keepdims=True)
        topic_counts = np.bincount(y, minlength=CLASSES)
        prior = (1 + topic_counts.astype(np.float32)) / (len(train) + CLASSES)
        mass = authors @ (d / (d + 2))
        posterior = (authors @ (counts / (d + 2)) + prior) / (mass + 1)
        self.history = np.clip(np.log(posterior / prior), -2, 2)
        self.prior = ((topic_counts + 1) / (len(train) + CLASSES)).astype(np.float32)
        degree = np.asarray(authors.sum(0)).ravel()
        self.weight = 1 / (1 + degree)
        self.self_weight = (authors @ self.weight)[:, None]
        self.mass = (authors @ (self.weight * (degree - 1)))[:, None]
        self.in_counts = np.asarray(incoming.sum(1))

    def apply(self, prob, power):
        author_totals = self.authors.T @ prob
        peer = self.authors @ (self.weight[:, None] * author_totals) - self.self_weight * prob
        ratios = ((self.prior + peer.clip(min=0)) / (1 + self.mass)) / self.prior
        change = power * self.history + .35 * np.log(ratios).clip(-2, 2)
        fixed = prob * np.exp(change)
        fixed /= fixed.sum(1, keepdims=True)
        # Incoming citation neighbors are the papers citing the current node.
        hop = (self.incoming @ change) / (3 + self.in_counts)
        out = fixed * np.exp(.5 * hop)
        return out / out.sum(1, keepdims=True)


def teacher_consensus(folder, calibration, device):
    total = None
    for seed in range(3):
        parts = []
        for tag, power in (("compact", 1), ("four_view", 1.5)):
            with np.load(folder / f"{tag}_s{seed}.npz", allow_pickle=False) as arr:
                prob = arr["prob"].astype(np.float32)
            if (prob.shape != (NODES, CLASSES) or not np.allclose(prob.sum(1), 1, atol=.002)
                    or (prob < 0).any()):
                raise ValueError(f"Invalid probabilities for {tag}, seed {seed}")
            parts.append(calibration.apply(prob, power))
        # The experiment archived each seed's consensus as FP16 before student training.
        stored = ((parts[0] + parts[1]) / 2).astype(np.float16)
        restored = torch.from_numpy(stored.astype(np.float32)).to(device)
        restored /= restored.sum(1, keepdim=True)
        total = restored if total is None else total + restored
        print(f"Calibrated RevGAT pair for seed {seed}", flush=True)
    return total / 3


def lexical_matrix(root, text, train):
    docs = documents(root, text)
    hasher = HashingVectorizer(n_features=2**19, alternate_sign=False, norm=None,
                               ngram_range=(1, 2), stop_words="english", dtype=np.float32)
    x = sp.vstack([hasher.transform(docs[i:i+1024]) for i in range(0, NODES, 1024)],
                  format="csr")
    del docs
    df = np.bincount(x[train].indices, minlength=x.shape[1])
    idf = (1 + np.log((len(train) + 1) / (df + 1))).astype(np.float32)
    idf[(df < 1) | (df > .025 * len(train))] = 0
    np.log(x.data, out=x.data)
    x.data += 1
    for start in range(0, len(x.data), 2_000_000):
        selected = slice(start, start + 2_000_000)
        x.data[selected] *= idf[x.indices[selected]]
    x.eliminate_zeros()
    return normalize(x, copy=False)


def lexical_vote(root, text, train, labels, query):
    # Only unlabeled nodes need a target. Their IDs are disjoint from the training index.
    x = lexical_matrix(root, text, train)
    index = x[train].T.tocsr()
    vote = np.zeros((len(query), CLASSES), np.float32)
    for start in range(0, len(query), 64):
        nodes = query[start:start+64]
        hits = (x[nodes] @ index).tocsr()
        rows = np.zeros((len(nodes), 32), np.int32)
        sim = np.zeros((len(nodes), 32), np.float32)
        for i in range(len(nodes)):
            lo, hi = hits.indptr[i:i+2]
            scores, pos = hits.data[lo:hi], hits.indices[lo:hi]
            k = min(32, len(scores))
            if k:
                keep = np.argpartition(scores, -k)[-k:]
                rows[i, :k], sim[i, :k] = pos[keep], scores[keep]
        w = np.exp((sim - sim.max(1, keepdims=True)) / .06)
        w[sim <= 0] = 0
        w /= np.maximum(w.sum(1, keepdims=True), 1e-10)
        out = vote[start:start+len(nodes)]
        np.add.at(out, (np.arange(len(nodes))[:, None], labels[rows]), w)
        out[out.sum(1) == 0] = 1 / CLASSES
    return vote


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data" / "ogbn_arxiv")
    p.add_argument("--text", type=Path, default=HERE / "data" / "titleabs.tsv.gz")
    p.add_argument("--upstream", type=Path, default=HERE / "upstream")
    p.add_argument("--output", type=Path, default=HERE / "runs" / "rebuilt_targets.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Device for the final float32 reductions; the archived targets used CUDA")
    args = p.parse_args()
    train = split(args.data, "train")
    query = np.concatenate([split(args.data, k) for k in ("valid", "test")])
    if len(np.intersect1d(query, train)):
        raise ValueError("Queries overlap training nodes")
    train_y = labels_for(args.data, train)
    authors = sp.load_npz(args.upstream / "paper_author.npz")
    calibration = AuthorCalibration(authors, adjacency(args.data).T.tocsr(), train, train_y)
    consensus = teacher_consensus(args.upstream, calibration, args.device)
    del calibration, authors
    vote = lexical_vote(args.data, args.text, train, train_y, query)
    prob = .75 * consensus[query] + .25 * torch.from_numpy(vote).to(args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, ids=query.astype(np.int32), prob=prob.cpu().numpy())
    print(f"Saved {len(query)} float32 targets to {args.output}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
