"""
Yuli Tshuva.
s2n_toy.py - S2N (Kim & Oh, ICML 2024; external/S2N, github.com/dongkwan-kim/S2N) on the toy datasets.

Their code pins torch 1.9 / PyG 2.0.2 / Lightning 1.5, which does not run on our GPUs, so this is their
S2N+0 path rewritten line by line in plain torch + PyG (the files it follows are named below):
  data   (data_sub.read_subgnn_data, sub2node.SubgraphToNode): subgraphs ordered train, val, test; the
         graph undirected; edge weights W = M (A + I) M^T, M the subgraph-by-node membership matrix
         (s2n_mapping_matrix_type unnormalized, s2n_target_matrix adjacent_with_self_loops).
         Split k sees the subgraphs up to its own (train: train; val: train + val; test: all), and
         its block of W is normalized with the train block's statistics (use_consistent_processing):
         standardize, truncate at a1 + a2, (w - a1) / a2, weights below 0 dropped (edge_thres 0)
         (sub2node.func_normalize "standardize_then_trunc_thres_max_linear", a1/a2 = post_edge_normalize_arg_1/2).
  model  (model.GraphNeuralModel, model_utils.GraphEncoder): a subgraph's input is the sum of its
         members' GLASS vectors, trained (VersatileEmbedding, not frozen; DeepSets with no layers);
         then L layers of GCNConv or GCN2Conv, each: edge dropout -> conv (edge weights) -> BatchNorm
         (use_bn) -> + Linear skip (use_skip) -> ReLU -> dropout; out = x + encoder(x) (use_s2n_jk sum);
         logits = Linear(Dropout(out)). Hidden 64, the size of the vectors.
  train  (run_main.train, Lightning): one full-graph step per epoch, Adam with weight decay, gradient
         norm clipping, ReduceLROnPlateau(0.7, min 5e-5) on the validation loss, max_epochs of their
         datamodule config, the checkpoint with the best validation micro-F1 (the first one) is tested.
Config fields (their yaml names): model GCNConv/GCN2Conv, num_layers, use_bn, use_skip, dropout_channels,
dropout_edges, learning_rate, weight_decay, gradient_clip_val, post_edge_normalize_arg_1/2,
alpha/theta/shared_weights (GCN2), max_epochs.
"""

# Imports
from os.path import join
import copy
import csv
import json
import numpy as np
import os
import time
import toy_data
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

S2N_CONFIGS = join("external", "S2N", "configs")
TRIAL_FIELDS = ["dataset", "backbone", "readout", "trial", "seed", "train_f1", "val_f1", "test_f1",
                "epochs", "seconds", "hps"]
MODELS = {"gcn": "GCNConv", "gcn2": "GCN2Conv"}


# ---------------------------------------------------------------------------
# Their configs (the starts of the search)
# ---------------------------------------------------------------------------

def published(base, model):
    """S2N's tuned config for this benchmark and model (configs/{model,datamodule}/.../s2n/...)."""
    with open(join(S2N_CONFIGS, "model", model, "s2n", f"for-{base}.yaml")) as f:
        m = yaml.safe_load(f)
    with open(join(S2N_CONFIGS, "datamodule", "s2n", base, f"for-{model}.yaml")) as f:
        d = yaml.safe_load(f)
    lk = m.get("layer_kwargs") or {}
    hps = {"model": model, "num_layers": int(m["num_layers"]), "use_bn": bool(m.get("use_bn", False)),
           "use_skip": bool(m.get("use_skip", False)), "dropout_channels": round(float(m["dropout_channels"]), 4),
           "dropout_edges": round(float(m["dropout_edges"]), 4), "learning_rate": float(m["learning_rate"]),
           "weight_decay": float(m["weight_decay"]), "gradient_clip_val": float(m.get("_gradient_clip_val", 0.0)),
           "post_edge_normalize_arg_1": float(d["post_edge_normalize_arg_1"]),
           "post_edge_normalize_arg_2": float(d["post_edge_normalize_arg_2"]),
           "max_epochs": int(d["_max_epochs"]), "hidden": 64}
    if model == "gcn2":
        hps.update({"alpha": float(lk["alpha"]), "theta": round(float(lk["theta"]), 4),
                    "shared_weights": bool(lk["shared_weights"])})
    return hps


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_graphs(name, toy_root, a1, a2):
    """
    :return: dict with members (node ids, subgraph ids) in train-val-test order, y, n_subs,
             n_nodes, the split sizes, and per split (edge_index, edge_weight) over its subgraphs.
    """
    ds = toy_data.read_toy(name, toy_root)
    order = np.concatenate([np.flatnonzero(ds["split"] == k) for k in (0, 1, 2)])
    subs = [np.unique(ds["subgraphs"][i]) for i in order]
    classes = sorted(set(ds["labels"]), key=lambda c: (len(c), c))
    y = torch.tensor([classes.index(ds["labels"][i]) for i in order])
    n, s = ds["n_nodes"], len(subs)
    sizes = [int((ds["split"] == k).sum()) for k in (0, 1, 2)]
    ends = [sizes[0], sizes[0] + sizes[1], s]

    member_node = torch.from_numpy(np.concatenate(subs))
    member_sub = torch.cat([torch.full((len(x),), i, dtype=torch.long) for i, x in enumerate(subs)])
    # A + I, undirected
    e = torch.from_numpy(ds["edges"].T.copy())
    e = e[:, e[0] != e[1]]
    loops = torch.arange(n).repeat(2, 1)
    a = torch.sparse_coo_tensor(torch.cat([e, e.flip(0), loops], 1), torch.ones(2 * e.size(1) + n),
                                (n, n)).coalesce()
    m = torch.sparse_coo_tensor(torch.stack([member_sub, member_node]), torch.ones(len(member_node)), (s, n)).coalesce()
    w = torch.sparse.mm(torch.sparse.mm(m, a), m.t().coalesce()).to_dense()  # [S, S]

    stats = None
    graphs = []
    trunc = a1 + a2
    for end in ends:
        block = w[:end, :end].clone()
        if stats is None:  # the train block's
            stats = (block.mean(), block.std())
        block = (block - stats[0]) / stats[1]
        block[block >= trunc] = trunc
        block = (block - a1) / (trunc - a1)
        block[block < 0] = 0
        idx = block.nonzero().t()
        graphs.append((idx, block[idx[0], idx[1]]))
    return {"member_node": member_node, "member_sub": member_sub, "y": y, "n_subs": s, "n_nodes": n,
            "ends": ends, "graphs": graphs, "n_classes": len(classes)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class S2N(nn.Module):
    def __init__(self, emb, hps, n_classes):
        super().__init__()
        from torch_geometric.nn import GCNConv, GCN2Conv
        h = hps["hidden"]
        assert emb.size(1) == h, "use_s2n_jk sum needs the input size to equal the hidden size"
        self.hps = hps
        self.emb = nn.Embedding.from_pretrained(emb.clone(), freeze=False)
        self.convs, self.bns, self.skips = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(hps["num_layers"]):
            if hps["model"] == "gcn":
                self.convs.append(GCNConv(h, h))
            else:
                self.convs.append(GCN2Conv(h, alpha=hps["alpha"], theta=hps["theta"], layer=i + 1,
                                           shared_weights=hps["shared_weights"]))
            if hps["use_bn"]:
                self.bns.append(nn.BatchNorm1d(h))
            if hps["use_skip"]:
                self.skips.append(nn.Linear(h, h))
        self.out = nn.Sequential(nn.Dropout(hps["dropout_channels"]), nn.Linear(h, n_classes))

    def forward(self, member_node, member_sub, n_subs, edge_index, edge_weight):
        x = torch.zeros(n_subs, self.emb.embedding_dim, device=edge_weight.device).index_add_(
            0, member_sub, self.emb(member_node))
        x0, h = x, x
        for i, conv in enumerate(self.convs):
            ei, ew = edge_index, edge_weight
            if self.training and self.hps["dropout_edges"] > 0:  # PyG dropout_adj
                keep = torch.rand(ei.size(1), device=ei.device) >= self.hps["dropout_edges"]
                ei, ew = ei[:, keep], ew[keep]
            before = h
            h = conv(h, ei, ew) if self.hps["model"] == "gcn" else conv(h, x0, ei, ew)
            if self.hps["use_bn"]:
                h = self.bns[i](h)
            if self.hps["use_skip"]:
                h = h + self.skips[i](before)
            h = F.dropout(F.relu(h), p=self.hps["dropout_channels"], training=self.training)
        return self.out(x + h)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_seed(data, emb, hps, seed, epoch_cap, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = S2N(emb, hps, data["n_classes"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hps["learning_rate"], weight_decay=hps["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.7, min_lr=5e-5)
    y = data["y"].to(device)
    ends = data["ends"]
    starts = [0, ends[0], ends[1]]
    split_inputs = []
    for k in range(3):
        mask = data["member_sub"] < ends[k]
        ei, ew = data["graphs"][k]
        split_inputs.append((data["member_node"][mask].to(device), data["member_sub"][mask].to(device), ends[k],
                             ei.to(device), ew.float().to(device)))

    def logits_of(k):
        return model(*split_inputs[k])[starts[k]:ends[k]]

    @torch.no_grad()
    def score(k):
        model.eval()
        out = logits_of(k)
        return float((out.argmax(1) == y[starts[k]:ends[k]]).float().mean()), float(
            F.cross_entropy(out, y[starts[k]:ends[k]]))

    best_val, best = -1.0, None
    epochs = min(hps["max_epochs"], epoch_cap)
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(logits_of(0), y[:ends[0]])
        loss.backward()
        if hps["gradient_clip_val"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), hps["gradient_clip_val"])
        opt.step()
        val_f1, val_loss = score(1)
        sched.step(val_loss)
        if val_f1 > best_val:  # Lightning's ModelCheckpoint keeps the first best
            best_val = val_f1
            best = {"val_f1": val_f1, "train_f1": score(0)[0], "test_f1": score(2)[0], "epochs": epoch + 1}
    return best


def run_trial(job_path, toy_root, epoch_cap):
    with open(job_path) as f:
        job = json.load(f)
    name, hps, path = job["dataset"], job["hps"], job["csv"]
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f) if r.get("seed") and r.get("test_f1")}
    todo = [s for s in job["seeds"] if s not in done]
    if not todo:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    data = build_graphs(name, toy_root, hps["post_edge_normalize_arg_1"], hps["post_edge_normalize_arg_2"])
    emb = torch.load(join(toy_data.dir_of(name, toy_root), toy_data.EMB_FILE), map_location="cpu").detach().float()
    print(f"[{name}] S2N trial {job['number']}: built in {time.time() - start:.1f}s, seeds {todo}\n{hps}", flush=True)
    for seed in todo:
        start = time.time()
        res = run_seed(data, emb, hps, seed, epoch_cap, device)
        row = {"dataset": name, "backbone": f"s2n_{hps['model']}", "readout": "sum", "trial": job["number"],
               "seed": seed, "train_f1": round(res["train_f1"], 4), "val_f1": round(res["val_f1"], 4),
               "test_f1": round(res["test_f1"], 4), "epochs": res["epochs"],
               "seconds": round(time.time() - start, 1), "hps": json.dumps(hps)}
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[{name}] seed {seed}: val {res['val_f1']:.4f}, test {res['test_f1']:.4f} "
              f"(best epoch {res['epochs']}, {time.time() - start:.0f}s)", flush=True)
        threshold = job.get("prune_below")
        if seed == 0 and threshold is not None and res["val_f1"] < threshold:
            print(f"[{name}] pruned: seed 0 val below the median {threshold:.4f}", flush=True)
            return
