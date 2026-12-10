"""Predict with the final ogbn-arxiv student or train it from the frozen soft targets."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inputs import BUCKETS, CLASSES, NODES, Dataset, sparse_tensor, tokens

HERE = Path(__file__).resolve().parent


class Student(nn.Module):
    def __init__(self, graph_width):
        super().__init__()
        self.words = nn.EmbeddingBag(BUCKETS, 40, mode="sum")
        nn.init.normal_(self.words.weight, std=.03)
        self.word_norm = nn.BatchNorm1d(120)
        self.head = nn.Sequential(
            nn.Linear(graph_width + 120, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.4),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.4),
            nn.Linear(256, 40))

    @torch.no_grad()
    def neighbors(self, words, weights, outgoing, incoming):
        lexical = torch.cat([self.words(w, per_sample_weights=v) for w, v in
                             zip(words.split(2048), weights.split(2048))])
        return torch.cat((outgoing @ lexical, incoming @ lexical), dim=1)

    def forward(self, graph, words, weights, neighbors):
        own = self.words(words, per_sample_weights=weights)
        lexical = self.word_norm(torch.cat((own, neighbors), dim=1))
        return self.head(torch.cat((graph, lexical), dim=1))


class Inputs:
    def __init__(self, root, text, data, device):
        self.device = device
        self.words, self.weights = tokens(root, text, data.ids["train"], device)
        self.outgoing = sparse_tensor(data.outgoing, device)
        self.incoming = sparse_tensor(data.incoming, device)
        self.graph = data.graph_features()

    def cache(self, model):
        return model.neighbors(self.words, self.weights, self.outgoing, self.incoming)

    def predict(self, model, ids, cache):
        ix = ids.to(self.device)
        graph = self.graph[ids].to(self.device, dtype=torch.float32)
        return model(graph, self.words[ix], self.weights[ix], cache[ix])


@torch.no_grad()
def infer(model, inp):
    model.eval()
    cache = inp.cache(model)
    return torch.cat([inp.predict(model, ids, cache).softmax(1).cpu()
                      for ids in torch.arange(len(inp.graph)).split(2048)]).numpy()


def load_targets(path, data, device):
    ids = np.concatenate((data.ids["valid"], data.ids["test"]))
    with np.load(path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["ids"], ids)
        prob = stored["prob"]
    if (prob.shape != (len(ids), CLASSES) or prob.dtype != np.float32 or
            not np.isfinite(prob).all() or (prob < 0).any() or
            not np.allclose(prob.sum(1), 1, atol=1e-5)):
        raise ValueError("Invalid float32 soft targets for the official unlabeled nodes")
    # Keep direct OGB-node indexing inside the training loop.
    target = torch.zeros((NODES, CLASSES), dtype=torch.float32, device=device)
    target[torch.from_numpy(ids).to(device)] = torch.from_numpy(prob).to(device)
    return target


def fit(inp, data, targets, seed, epochs):
    torch.manual_seed(seed)
    device = inp.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = Student(inp.graph.shape[1]).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.words.parameters(), "lr": .002},
        {"params": model.word_norm.parameters(), "lr": .0015},
        {"params": model.head.parameters(), "lr": .0015}], weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00015)
    train, valid = [torch.from_numpy(data.ids[k]) for k in ("train", "valid")]
    unlabeled = torch.from_numpy(np.concatenate((data.ids["valid"], data.ids["test"])))
    yt = torch.from_numpy(data.y[data.ids["train"]]).to(device)
    yv = torch.from_numpy(data.y[data.ids["valid"]]).to(device)
    best, best_epoch = -1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        cached = inp.cache(model)
        batches = torch.randperm(len(train)).split(1024)
        auxiliary = unlabeled[torch.randperm(len(unlabeled))].tensor_split(len(batches))
        for labeled, others in zip(batches, auxiliary):
            ids = torch.cat((train[labeled], others))
            logits = inp.predict(model, ids, cached)
            supervised = F.cross_entropy(logits[:len(labeled)], yt[labeled.to(device)],
                                         label_smoothing=.04)
            soft_labels = targets[others.to(device)]
            distill = -(soft_labels * logits[len(labeled):].log_softmax(1)).sum(1).mean()
            loss = .35 * supervised + .65 * distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            cached = inp.cache(model)
            pred = torch.cat([inp.predict(model, ids, cached).argmax(1)
                              for ids in valid.split(2048)])
            correct = int((pred == yv).sum())
        if correct > best:
            best, best_epoch = correct, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(state)
    prob = infer(model, inp)
    meta = dict(seed=seed, valid_acc=best / len(valid), best_epoch=best_epoch,
                epochs_run=epoch, epochs_limit=epochs,
                trainable_params=sum(p.numel() for p in model.parameters()),
                peak_allocated_mib=(torch.cuda.max_memory_allocated(device) / 2**20
                                    if device.type == "cuda" else None))
    return prob, meta, {k: v.cpu() for k, v in state.items()}


def save_predictions(path, prob):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, pred=prob.argmax(1).astype(np.uint8), prob=prob.astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pred = sub.add_parser("predict", help="Run the stored student on all 169,343 nodes")
    train = sub.add_parser("train", help="Fit student parameters using the frozen soft targets")
    for p in (pred, train):
        p.add_argument("--data", type=Path, default=HERE / "data" / "ogbn_arxiv")
        p.add_argument("--text", type=Path, default=HERE / "data" / "titleabs.tsv.gz")
    pred.add_argument("--device", default="cpu")
    pred.add_argument("--checkpoint", type=Path, default=HERE / "artifacts" / "student_s0.pt")
    pred.add_argument("--out", type=Path, default=HERE / "runs" / "predictions.npz")
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--targets", type=Path, default=HERE / "artifacts" / "targets.npz")
    train.add_argument("--seeds", type=int, nargs="+", default=[0])
    train.add_argument("--output", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    start = time.perf_counter()
    device = torch.device(args.device)
    data = Dataset(args.data, for_training=args.command == "train")
    inp = Inputs(args.data, args.text, data, device)
    if args.command == "predict":
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = Student(inp.graph.shape[1]).to(device)
        model.load_state_dict(state["state_dict"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ready = time.perf_counter()
        probs = infer(model, inp)
        inferred = time.perf_counter()
        save_predictions(args.out, probs)
        print(json.dumps(dict(nodes=len(probs), preprocess_s=ready-start,
                              forward_s=inferred-ready, elapsed_s=time.perf_counter()-start)))
        return
    targets = load_targets(args.targets, data, device)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        started = time.perf_counter()
        probs, meta, state = fit(inp, data, targets, seed, epochs=60)
        meta["fit_seconds"] = round(time.perf_counter() - started, 2)
        stem = args.output / f"student_s{seed}"
        torch.save(dict(state_dict=state, authors=False), stem.with_suffix(".pt"))
        save_predictions(stem.with_suffix(".npz"), probs)
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
