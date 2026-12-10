"""Single-view SimTeG RevGAT, following src/misc/revgat/{main,model_rev}.py.

The published two-layer model uses only first/last GATConv, without an
intermediate invertible block. Source-only attention allows one sparse product
for both the edge-softmax numerator and denominator. No test labels are read.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from feature_inputs import graph, read_split_labels, tensor_csr

ROOT = Path(__file__).resolve().parent / "data"


class CitationGraph:
    def __init__(self, raw, device):
        a = graph(raw)
        a.setdiag(1)
        a.sort_indices()
        self.a = tensor_csr(a, device)
        self.sqrt_degree = torch.tensor(np.sqrt(np.diff(a.indptr)).astype(np.float32),
                                        device=device).view(-1, 1, 1)

    def adjacency(self, training):
        if not training:
            return self.a
        # A single dropped edge set is shared across heads, as in the DGL model.
        m = self.a.values().numel()
        keep = torch.ones_like(self.a.values())
        removed = torch.randperm(m, device=keep.device)[:int(0.46 * m)]
        keep[removed] = 0
        return torch.sparse_csr_tensor(self.a.crow_indices(), self.a.col_indices(), keep,
                                       size=self.a.shape, device=keep.device)


class SourceAttention(nn.Module):
    def __init__(self, in_width, heads, out_width):
        super().__init__()
        self.heads, self.width = heads, out_width
        self.proj = nn.Linear(in_width, heads * out_width, bias=False)
        self.skip = nn.Linear(in_width, heads * out_width, bias=False)
        self.attn = nn.Parameter(torch.empty(1, heads, out_width))
        for w in (self.proj.weight, self.skip.weight, self.attn):
            nn.init.xavier_normal_(w, gain=math.sqrt(2))

    def forward(self, x, graph):
        z = self.proj(x).reshape(len(x), self.heads, self.width)
        degree = graph.sqrt_degree.to(z.dtype)
        z = z / degree
        logits = F.leaky_relu((z * self.attn.to(z.dtype)).sum(-1, keepdim=True).float(), 0.2)
        # A head-wise constant cancels between softmax numerator and denominator.
        mass = (logits - logits.amax(0, keepdim=True).detach()).exp()
        inp = torch.cat([z.float() * mass, mass], dim=2).flatten(1).contiguous()
        adj = graph.adjacency(self.training)
        with torch.autocast(x.device.type, enabled=False):
            pooled = (adj @ inp).reshape(len(x), self.heads, self.width + 1)
        mean = pooled[:, :, :-1] / pooled[:, :, -1:].clamp_min(1e-20)
        return (mean.to(z.dtype) * degree).flatten(1) + self.skip(x)


class RevGAT(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.bn_in = nn.BatchNorm1d(dim + 40)
        self.first = SourceAttention(dim + 40, 2, hidden)
        self.bn = nn.BatchNorm1d(2 * hidden)
        self.last = SourceAttention(2 * hidden, 1, 40)
        self.bias = nn.Parameter(torch.zeros(40))

    def forward(self, feats, label_feats, graph):
        x = F.dropout(self.bn_in(torch.cat([feats, label_feats], dim=1)), 0.37, self.training)
        h = F.relu(self.bn(self.first(x, graph)))
        return self.last(F.dropout(h, 0.58, self.training), graph) + self.bias


def iterated(model, x, graph, anchors, known):
    label_feat = torch.zeros((len(x), 40), dtype=x.dtype, device=x.device)
    label_feat[anchors] = known
    with torch.no_grad():
        for _ in range(2):
            pred = model(x, label_feat, graph)
            label_feat = pred.softmax(1).to(x.dtype)
            label_feat[anchors] = known
    return model(x, label_feat, graph)


def run(args, x, graph, train, valid, yt, yv, seed, digest, teacher=None):
    torch.manual_seed(seed)
    model = RevGAT(x.shape[1], args.hidden).to(x.device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.002, weight_decay=0)
    name = f"revgat_{args.view}_h{args.hidden}"
    stem = args.output / f"{name}_s{seed}"
    log = stem.with_suffix(".log")
    best, best_epoch = -1, 0
    begin = time.monotonic()
    onehot = F.one_hot(yt, num_classes=40).to(x.dtype)
    if teacher is not None:
        unknown = torch.ones(len(x), device=x.device, dtype=torch.bool)
        unknown[train] = False
        # Only soft teacher predictions supervise the unlabeled nodes.
        target = F.softmax(teacher[unknown].float() / .7, dim=1)
    amp = x.dtype == torch.bfloat16
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.param_groups[0]["lr"] = .002 * min(epoch / 50, 1)
        mask = torch.rand(len(train), device=x.device) < .5
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = iterated(model, x, graph, train[mask], onehot[mask])
            ce = F.cross_entropy(pred[train[~mask]].float(), yt[~mask],
                                 reduction="none", label_smoothing=.02)
            loss = torch.log1p(ce / (1 - math.log(2))).mean()
            if teacher is not None:
                log_prob = F.log_softmax(pred[unknown].float() / .7, dim=1)
                distill = F.kl_div(log_prob, target, reduction="batchmean") * .7**2
                loss = .05 * loss + .95 * distill
        loss.backward()
        optimizer.step()
        del pred, loss
        if epoch % args.eval_interval and epoch not in (1, args.epochs):
            continue
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = iterated(model, x, graph, train, onehot).float()
            prob = logits.softmax(1)
            accuracy = float((prob[valid].argmax(1) == yv).double().mean())
        if accuracy > best:
            best_epoch, best = epoch, accuracy
            exact_pred = logits.argmax(1).cpu().numpy().astype(np.uint8)
            # The official ensemble averages logits (2:2:1:1:1); keep both forms.
            np.savez(stem.with_suffix(".npz"), pred=exact_pred, prob=prob.half().cpu().numpy(),
                     logits=logits.half().cpu().numpy(), valid_acc=best, seed=seed)
            if getattr(args, "save_checkpoint", False):
                weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                torch.save({"model_state": weights, "valid_acc": best, "best_epoch": best_epoch,
                            "hidden": args.hidden, "input_width": x.shape[1]}, stem.with_suffix(".pt"))
        info = dict(method=name, seed=seed, valid_acc=best, best_epoch=best_epoch,
                    trainable_parameters=sum(v.numel() for v in model.parameters()),
                    epochs_run=epoch, epochs_limit=args.epochs, eval_interval=args.eval_interval,
                    hidden_per_head=args.hidden, heads=2, feature_sha256=digest,
                    peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                    seconds=round(time.monotonic()-begin, 2), mixed_bfloat16=amp)
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf8")
        line = f"epoch={epoch} valid={accuracy:.5f} best={best:.5f} peak_gib={info['peak_gpu_gib']} seconds={info['seconds']}"
        with log.open("w" if epoch == 1 else "a", encoding="utf8") as f:
            print(line, file=f)
        print(f"{name} seed={seed} {line}", flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--features", type=Path, default=ROOT / "simteg_e5.pt")
    p.add_argument("--view", default="e5_fp32")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--eval-interval", type=int, default=5)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true", dest="fp32")
    precision.add_argument("--bf16", action="store_false", dest="fp32")
    p.set_defaults(fp32=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    with args.features.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    x = torch.load(args.features, weights_only=True, map_location="cpu")
    assert x.ndim == 2 and x.shape[0] == 169343
    x = x.to("cuda", dtype=torch.float32 if args.fp32 else torch.bfloat16)
    g = CitationGraph(args.data, "cuda")
    ids, labels = read_split_labels(args.data)
    train, valid = [torch.as_tensor(v, device="cuda") for v in ids]
    yt, yv = [torch.as_tensor(v, device="cuda") for v in labels]
    for seed in args.seeds:
        run(args, x, g, train, valid, yt, yv, seed, digest)


if __name__ == "__main__":
    main()
