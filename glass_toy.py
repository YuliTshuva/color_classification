"""
Yuli Tshuva.
glass_toy.py - GLASS's own code (external/GLASS, a clone of its repository) on the toy datasets
(toy_data.py). Run with external/GLASS as the working directory (run_toy.py starts it there); it
lives here because external/GLASS is its own git repository.

  python ../../glass_toy.py emb <toy name> <toy root> <out dir> <optuna trials>
      GNNEmb.py unchanged (self-supervised link prediction from node ids, its own Optuna search),
      the way GLASS made its Emb/<name>_64.pt for the real datasets. No labels are used.
  python ../../glass_toy.py trial <job json> <toy root> <epoch cap>
      GLASSTest.py's training of one config (--use_nodeid --use_maxzeroone, the real-dataset
      recipe), one row per seed in the job's CSV. Copied from GLASSTest.test with three changes:
        - the fixed split of the toy files (GLASS's loader would swap val and test when val is smaller),
        - the epoch is chosen by validation micro-F1 (accuracy) on every dataset, the metric all three
          methods report (GLASSTest uses the positive-class F1 on binary data),
        - test is read at that epoch only. GLASSTest keeps the best test over epochs whose validation
          ties the best, which looks at test.
      Seed s uses GLASS's seeding of repeat s: set_seed(2^s - 1).
"""

# Imports
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(ROOT, "external", "GLASS")
sys.path.insert(0, HERE)  # GLASS's own datasets and impl
sys.path.append(ROOT)  # toy_data

from impl import models, SubGDataset, train, utils, config  # noqa: E402
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss  # noqa: E402
from torch.nn.utils.rnn import pad_sequence  # noqa: E402
from torch.optim import Adam, lr_scheduler  # noqa: E402
import csv  # noqa: E402
import datasets  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import numpy as np  # noqa: E402
import random  # noqa: E402
import runpy  # noqa: E402
import time  # noqa: E402
import toy_data  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

TRIAL_FIELDS = ["dataset", "backbone", "readout", "trial", "seed", "train_f1", "val_f1", "test_f1",
                "epochs", "seconds", "hps"]  # run_gpen_compare's
MAX_EPOCHS = 300  # GLASSTest's


def load_toy_graph(name, toy_root, ds=None):
    """The toy dataset as GLASS's real-dataset loader builds it, with the split of the file."""
    ds = ds or toy_data.read_toy(name, toy_root)
    classes = sorted(set(ds["labels"]), key=lambda c: (len(c), c))
    y = torch.tensor([classes.index(l) for l in ds["labels"]], dtype=torch.float)
    pos = pad_sequence([torch.tensor(s) for s in ds["subgraphs"]], batch_first=True, padding_value=-1)
    edge_index = torch.from_numpy(ds["edges"].T.copy())
    num_node = max(int(pos.max()), int(edge_index.max())) + 1
    return datasets.BaseGraph(torch.empty((num_node, 1, 0)), edge_index, torch.ones(edge_index.shape[1]),
                              pos, y, torch.from_numpy(ds["split"]))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def embed(name, toy_root, out_dir, n_trials):
    os.makedirs(out_dir, exist_ok=True)
    for f in (f"{name}.db", f"{name}_64.pt"):  # a cut-off run restarts from nothing
        if os.path.exists(os.path.join(out_dir, f)):
            os.remove(os.path.join(out_dir, f))
    datasets.load_dataset = lambda n: load_toy_graph(n, toy_root)
    sys.argv = ["GNNEmb.py", "--use_nodeid", "--device", "0", "--dataset", name, "--name", name,
                "--path", out_dir.rstrip("/") + "/", "--optruns", str(n_trials)]
    runpy.run_path(os.path.join(HERE, "GNNEmb.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------

def accuracy(pred, y, binary):
    if binary:
        return float(((pred.flatten() > 0).float() == y.flatten()).float().mean())
    return float((pred.argmax(1) == y).float().mean())


@torch.no_grad()
def evaluate(gnn, loader, loss_fn, binary):
    gnn.eval()
    preds, ys = [], []
    for batch in loader:
        preds.append(gnn(*batch[:-1]))
        ys.append(batch[-1])
    pred, y = torch.cat(preds), torch.cat(ys)
    return accuracy(pred, y, binary), float(loss_fn(pred, y))


def run_seed(name, ds, emb, hps, seed, epoch_cap, synthetic):
    """GLASSTest.test for one repeat. :return: dict of train/val/test micro-F1 and epochs."""
    set_seed((1 << seed) - 1)
    g = load_toy_graph(name, None, ds)  # GLASSTest also rebuilds the graph every repeat
    binary = g.y.unique().shape[0] == 2
    if binary:
        g.y = g.y.to(torch.float)
        loss_fn = lambda x, y: BCEWithLogitsLoss()(x.flatten(), y.flatten())  # noqa: E731
        out_channels = 1
    else:
        g.y = g.y.to(torch.int64)
        loss_fn = CrossEntropyLoss()
        out_channels = int(g.y.unique().shape[0])
    g.setNodeIdFeature()
    max_deg = torch.max(g.x)
    g.to(config.device)
    trn = SubGDataset.GDataset(*g.get_split("train"))
    val = SubGDataset.GDataset(*g.get_split("valid"))
    tst = SubGDataset.GDataset(*g.get_split("test"))

    def loader(ds, bs, shuffle=True, drop_last=True):
        return SubGDataset.ZGDataloader(ds, bs, z_fn=utils.MaxZOZ, shuffle=shuffle, drop_last=drop_last)

    hidden, layers, jk = hps["hidden_dim"], hps["conv_layer"], bool(hps["jk"])
    conv = models.EmbZGConv(hidden, hidden, layers, max_deg=max_deg, activation=nn.ELU(inplace=True), jk=jk,
                            dropout=hps["dropout"],
                            conv=functools.partial(models.GLASSConv, aggr=hps["aggr"], z_ratio=hps["z_ratio"],
                                                   dropout=hps["dropout"]),
                            gn=True)
    conv.input_emb = nn.Embedding.from_pretrained(emb.clone(), freeze=False)
    mlp = nn.Linear(hidden * layers if jk else hidden, out_channels)
    pool = {"mean": models.MeanPool, "max": models.MaxPool, "sum": models.AddPool, "size": models.SizePool}
    gnn = models.GLASS(conv, nn.ModuleList([mlp]), nn.ModuleList([pool[hps["pool"]]()])).to(config.device)

    bs = hps["batch_size"]
    trn_loader = loader(trn, bs)
    val_loader, tst_loader = loader(val, bs, True, False), loader(tst, bs, True, False)
    num_div = tst.y.shape[0] / bs
    if synthetic:
        num_div /= 5
    optimizer = Adam(gnn.parameters(), lr=hps["lr"])
    scd = lr_scheduler.ReduceLROnPlateau(optimizer, factor=hps["resi"], min_lr=5e-5)
    best_val, best = 0.0, {"train_f1": 0.0, "val_f1": 0.0, "test_f1": 0.0, "epochs": 0}
    early_stop, i = 0, 0
    for i in range(min(MAX_EPOCHS, epoch_cap)):
        loss = train.train(optimizer, gnn, trn_loader, loss_fn)
        scd.step(loss)
        if i >= 100 / num_div:
            score, _ = evaluate(gnn, val_loader, loss_fn, binary)
            if score > best_val:
                early_stop, best_val = 0, score
                best = {"train_f1": evaluate(gnn, loader(trn, bs, False, False), loss_fn, binary)[0],
                        "val_f1": score, "test_f1": evaluate(gnn, tst_loader, loss_fn, binary)[0], "epochs": i + 1}
            elif score < best_val - 1e-5:
                early_stop += 1
        if best_val >= 1 - 1e-5:
            early_stop += 1
        if early_stop > 100 / num_div:
            break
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
    config.set_device(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ds = toy_data.read_toy(name, toy_root)
    emb = torch.load(os.path.join(toy_data.dir_of(name, toy_root), toy_data.EMB_FILE), map_location="cpu").detach()
    assert emb.size(1) == hps["hidden_dim"], "the pretrained vectors fix the hidden size"
    synthetic = toy_data.base_of(name) in toy_data.SYNTHETIC_BASES
    print(f"[{name}] GLASS trial {job['number']}: seeds {todo}\n{hps}", flush=True)
    for seed in todo:
        start = time.time()
        try:
            res = run_seed(name, ds, emb, hps, seed, epoch_cap, synthetic)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"[{name}] OOM on seed {seed}", flush=True)
            res = {"train_f1": -1.0, "val_f1": -1.0, "test_f1": -1.0, "epochs": 0}
        row = {"dataset": name, "backbone": "glass", "readout": hps["pool"], "trial": job["number"], "seed": seed,
               "train_f1": round(res["train_f1"], 4), "val_f1": round(res["val_f1"], 4),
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
        if res["val_f1"] < 0:
            return
        threshold = job.get("prune_below")
        if seed == 0 and threshold is not None and res["val_f1"] < threshold:
            print(f"[{name}] pruned: seed 0 val below the median {threshold:.4f}", flush=True)
            return
        torch.cuda.empty_cache()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "emb":
        embed(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == "trial":
        run_trial(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit(f"unknown mode {mode}")
