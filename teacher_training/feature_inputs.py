"""Feature transforms used by the two graph teachers."""
import csv
import hashlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

N = 169343



def read(path, dtype):
    return pd.read_csv(path, dtype=dtype, header=None).to_numpy()


def graph(root):
    edges = read(root / "raw/edge.csv.gz", np.int32)
    assert edges.shape == (1166243, 2)
    a = sp.csr_matrix((np.ones(len(edges), np.float32), edges.T), shape=(N, N))
    a = a.maximum(a.T)
    a.data.fill(1)
    return a


def tensor_csr(a, device):
    a = a.tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr), torch.from_numpy(a.indices),
                                   torch.from_numpy(a.data), size=a.shape).to(device)


def read_split_labels(root):
    indices = [read(root / f"split/time/{s}.csv.gz", np.int64).ravel()
               for s in ("train", "valid")]
    known = np.sort(np.concatenate(indices))
    rows = set(known.tolist())
    labels = pd.read_csv(root / "raw/node-label.csv.gz", header=None,
                         skiprows=lambda i: i not in rows).to_numpy().ravel()
    return indices, [labels[np.searchsorted(known, subset)] for subset in indices]


def rank_features(path, n_nodes):
    # Row i contains the LLM's ordered candidate class IDs for OGB node i.
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != "bbf78fbae7803e35b7cf8deae816e745fb2ca2f6275a9b09c65c482ca4c2a2d3":
        raise ValueError("Expected the official SimTeG GPT-candidate file")
    rows = list(csv.reader(payload.decode().splitlines()))
    if len(rows) != n_nodes:
        raise ValueError("Expected one candidate list per node")
    ranks = np.zeros((n_nodes, 40), dtype=np.float32)
    for node, row in enumerate(rows):
        classes = [int(c) for c in row]
        if len(set(classes)) != len(classes) or any(c < 0 or c >= 40 for c in classes):
            raise ValueError(f"Invalid candidate list for node {node}")
        ranks[node, classes] = 1 / np.arange(1, len(classes) + 1)
    return ranks


def load_feature(path, width):
    shape = (169343, width)
    if path.stat().st_size != np.prod(shape) * 2:
        raise ValueError(f"Unexpected TAPE float16 memmap size at {path}")
    value = np.memmap(path, mode="r", dtype=np.float16, shape=shape).astype(np.float32)
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite TAPE outputs at {path}")
    return value


def pca(x, train):
    matrix = torch.from_numpy(x)
    training = matrix[train]
    center = training.mean(0)
    training -= center
    scatter = training.T @ training
    _, axis = torch.linalg.eigh(scatter)
    matrix -= center
    return (matrix @ axis[:, -128:].contiguous()).numpy()
