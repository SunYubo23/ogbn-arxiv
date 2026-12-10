"""Inputs shared by training and transductive inference on the official OGB graph."""
import tarfile

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

NODES, CLASSES, BUCKETS, TERMS = 169343, 40, 20000, 96


def read_csv(path, dtype):
    return pd.read_csv(path, header=None, dtype=dtype).to_numpy()


def split(root, name):
    return read_csv(root / f"split/time/{name}.csv.gz", np.int64).ravel()


def labels_for(root, ids):
    """Read only requested rows of the official label file, including ID order."""
    selected = np.zeros(NODES, dtype=bool)
    selected[ids] = True
    values = pd.read_csv(root / "raw/node-label.csv.gz", header=None, dtype=np.int64,
                         skiprows=lambda i: not selected[i]).to_numpy().ravel()
    if len(values) != len(ids) or not np.all((values >= 0) & (values < CLASSES)):
        raise ValueError("Invalid labels or duplicate node IDs")
    return values[np.searchsorted(np.flatnonzero(selected), ids)]


def adjacency(root):
    edges = read_csv(root / "raw/edge.csv.gz", np.int32)
    if edges.shape != (1166243, 2):
        raise ValueError("Expected the official ogbn-arxiv citation graph")
    adj = sp.csr_matrix((np.ones(len(edges), np.float32), edges.T), shape=(NODES, NODES))
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data.fill(1)
    return adj


def row_mean(adj):
    sums = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1, sums, out=np.zeros_like(sums), where=sums > 0)
    return sp.diags(inv) @ adj


class Dataset:
    def __init__(self, root, for_training):
        self.ids = {name: split(root, name) for name in ("train", "valid", "test")}
        if not np.array_equal(np.sort(np.concatenate(list(self.ids.values()))), np.arange(NODES)):
            raise ValueError("Invalid official node split")
        self.y = np.full(NODES, -1, dtype=np.int64)
        ids = self.ids["train"]
        if for_training:
            ids = np.concatenate((ids, self.ids["valid"]))
        self.y[ids] = labels_for(root, ids)
        self.x = read_csv(root / "raw/node-feat.csv.gz", np.float32)
        if self.x.shape != (NODES, 128):
            raise ValueError("Invalid official node features")
        adj = adjacency(root)
        self.outgoing = row_mean(adj)
        self.incoming = row_mean(adj.T.tocsr())
        self.undirected = row_mean(adj.maximum(adj.T))

    def label_features(self, anchors):
        labels = np.zeros((NODES, CLASSES), dtype=np.float32)
        labels[anchors, self.y[anchors]] = 1
        near = self.undirected @ labels
        return np.concatenate((self.outgoing @ labels, self.incoming @ labels, near,
                               self.undirected @ near), axis=1)

    def graph_features(self):
        train = self.ids["train"]
        labels = self.label_features(train)
        for fold in np.array_split(np.random.default_rng(2026).permutation(train), 5):
            labels[fold] = self.label_features(np.setdiff1d(train, fold))[fold]
        near = self.undirected @ self.x
        graph = np.ascontiguousarray(np.concatenate((
            self.x, near, self.undirected @ near, self.outgoing @ self.x,
            self.incoming @ self.x, labels), axis=1))
        sample = graph[train]
        graph -= sample.mean(0)
        graph /= sample.std(0).clip(min=1e-5)
        return torch.from_numpy(graph.clip(-10, 10).astype(np.float16))


def documents(root, archive):
    mapping = pd.read_csv(root / "mapping/nodeidx2paperid.csv.gz").sort_values("node idx")
    if not np.array_equal(mapping["node idx"], np.arange(NODES)) or not mapping["paper id"].is_unique:
        raise ValueError("Invalid node-to-paper mapping")
    lookup = dict(zip(mapping["paper id"], mapping["node idx"]))
    docs = [None] * NODES
    with tarfile.open(archive, "r|gz") as tar:
        member = tar.next()
        if member is None or member.name != "titleabs.tsv" or not member.isfile():
            raise ValueError("Expected titleabs.tsv inside the official archive")
        with tar.extractfile(member) as stream:
            for row in stream:
                paper, title, abstract = row.decode("utf-8").rstrip("\r\n").split("\t", 2)
                idx = lookup.get(int(paper))
                if idx is not None:
                    if docs[idx] is not None:
                        raise ValueError(f"Duplicate paper {paper}")
                    docs[idx] = f"{title} {title} {abstract}"
    if sum(s is not None for s in docs) < .99 * NODES:
        raise ValueError("Title/abstract coverage below 99%")
    return [s or "" for s in docs]


def tokens(root, text, train, device):
    docs = documents(root, text)
    hasher = HashingVectorizer(n_features=BUCKETS, alternate_sign=False, norm=None,
                               ngram_range=(1, 2), stop_words="english", dtype=np.float32)
    counts = hasher.transform(docs)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts[train])
    mat = tfidf.transform(counts, copy=False)
    ids = np.zeros((NODES, TERMS), np.int32)
    weights = np.zeros_like(ids, dtype=np.float32)
    for i in range(NODES):
        lo, hi = mat.indptr[i:i + 2]
        ix, scores = mat.indices[lo:hi], mat.data[lo:hi]
        if len(ix) > TERMS:
            selected = np.argpartition(scores, -TERMS)[-TERMS:]
            ix, scores = ix[selected], scores[selected]
        ids[i, :len(ix)] = ix
        weights[i, :len(ix)] = scores / max(np.linalg.norm(scores), 1e-8)
    return torch.from_numpy(ids).to(device), torch.from_numpy(weights).to(device)


def sparse_tensor(adj, device):
    adj = adj.tocsr()
    adj.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(adj.indptr).to(device),
                                   torch.from_numpy(adj.indices).to(device),
                                   torch.from_numpy(adj.data).to(device), size=adj.shape,
                                   device=device)
