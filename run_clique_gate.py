"""
Yuli Tshuva.
run_clique_gate.py - the clique color with a learned gate that starts at zero.

Our model uses two edge colors, I (inside a subgraph) and O (all other edges). Here a third
color, C (every pair of members of one subgraph, our clique), is added. Every GNN layer
multiplies the clique's messages by its own learned scalar g, which starts at 0. So training
starts from the plain I_O model (each color is averaged on its own, so the clique edges do
not change the other colors' messages) and g grows only if the clique helps. g has no weight
decay, so nothing pulls it back to 0. g scales the clique's weight matrix, which is the same
as scaling its messages for sum, mean and gcn aggregation.

Variants, per dataset, on our current configuration (run_gnn_types.current):
  current  the configuration as it is (I_O), rerun here so the seeds are paired
  gate     the same configuration with the gated clique (I_O + C)
Each: seeds 0-9 on GLASS's split, test micro-F1. Nothing is selected, so the test is only read.

Usage (server, in cc/ with the venv active):
  python run_clique_gate.py --smoke --max-parallel 4     # cut_ratio, 1 seed, 15 epochs
  CUDA_VISIBLE_DEVICES=0,1,2,3 python run_clique_gate.py --max-parallel 4
  python run_clique_gate.py --collect

Results (results/clique_gate/): <dataset>/<variant>_<chunk>.csv (one row per seed),
<dataset>/gates_<chunk>.csv (each seed's final g per layer), summary.csv (per dataset: test of both
variants, the paired difference and its standard error, the mean final g).
Rerun the same command to resume: finished seeds are kept.
"""

# Imports
import run_gnn_types as gt  # its imports apply the factored copies patches
import run_hpo as rh
import copies_factored as cf
import run_gpen_compare as rgc
from models import RGCNLayer
from os.path import join
import argparse
import json
import os
import pandas as pd
import subprocess
import sys
import time
import torch
import torch.nn as nn

RESULTS = join("results", "clique_gate")
DATASETS = ["em_user", "hpo_metab", "cut_ratio"]
VARIANTS = ["current", "gate"]
SEEDS = list(range(10))
CHUNK = 5  # seeds per job
SMOKE = {"datasets": ["cut_ratio"], "seeds": [0], "epochs": 15}


# ---------------------------------------------------------------------------
# The gate (applied in the child processes)
# ---------------------------------------------------------------------------

_models = []  # the GNNs built in this process, the last one is the one being trained


def add_gate(gnn, rel):
    """Give every RGCNLayer of gnn a scalar gate on relation rel, at zero."""
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.weight_raw = layer._parameters.pop("weight")  # the per-color weights, as trained before
            layer.clique_gate = nn.Parameter(torch.zeros(1))
            layer.clique_gate.no_decay = True
            layer.clique_rel = rel
    return gnn


def gated_weight(layer):
    """The layer's weights with the clique color's matrix times its gate."""
    w = layer.weight_raw
    scale = torch.ones(w.size(0), device=w.device, dtype=w.dtype)
    scale = torch.cat([scale[:layer.clique_rel], layer.clique_gate, scale[layer.clique_rel + 1:]])
    return w * scale.view(-1, 1, 1)


def patch_gate():
    inner_forward, inner_rgcn, inner_train, inner_adamw = RGCNLayer.forward, rgc.RGCN, rh.train, torch.optim.AdamW

    def forward(self, x, *args, **kwargs):
        if getattr(self, "clique_gate", None) is not None:
            self.weight = gated_weight(self)  # a plain tensor, recomputed every call
        return inner_forward(self, x, *args, **kwargs)

    def rgcn(*args, **kwargs):
        gnn = inner_rgcn(*args, **kwargs)
        hps = cf._run["hps"]
        if hps is not None and hps.get("clique_gate"):
            colors = [list(c) for c in hps["coloring"]]
            assert colors.count(["C"]) == 1 and kwargs["num_relations"] == len(colors), (colors, kwargs)
            add_gate(gnn, colors.index(["C"]))
            _models.append(gnn)
        return gnn

    def adamw(params, **kwargs):
        """AdamW with no weight decay on the gates."""
        params = list(params)
        gates = [p for p in params if getattr(p, "no_decay", False)]
        rest = [p for p in params if not getattr(p, "no_decay", False)]
        groups = [{"params": rest}] + ([{"params": gates, "weight_decay": 0.0}] if gates else [])
        return inner_adamw(groups, **kwargs)

    def train(split, hps, epochs, seed):
        res = inner_train(split, hps, epochs=epochs, seed=seed)
        if hps.get("clique_gate") and _models:
            gates = [round(m.clique_gate.item(), 4) for m in _models[-1].modules() if isinstance(m, RGCNLayer)]
            print(f"  seed {seed}: final gates {gates}", flush=True)
            path = JOB["gates"]
            new = not os.path.exists(path)
            with open(path, "a") as f:
                if new:
                    f.write("seed,layer,gate\n")
                f.writelines(f"{seed},{i},{g}\n" for i, g in enumerate(gates))
        return res

    RGCNLayer.forward, rgc.RGCN, rh.train, torch.optim.AdamW = forward, rgcn, train, adamw


JOB = {}  # the child's job: where its gates go


def run_child(job_path, data_root, epochs):
    with open(job_path) as f:
        JOB.update(json.load(f))
    patch_gate()
    rh.run_trial(job_path, data_root, epochs)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def variant_hps(name, variant):
    hps = dict(gt.current(name)[0])
    if variant == "gate":
        hps["coloring"] = [list(c) for c in hps["coloring"]] + [["C"]]
        hps["clique_gate"] = True
    return hps


def jobs_of(root, names, seeds):
    out = []
    for name in names:
        for variant in VARIANTS:
            hps = variant_hps(name, variant)
            for i in range(0, len(seeds), CHUNK):
                chunk = seeds[i:i + CHUNK]
                csv = join(root, name, f"{variant}_{i // CHUNK}.csv")
                df = gt.read_csv(csv)
                if df is not None and set(chunk) <= set(df["seed"]):
                    continue
                out.append({"dataset": name, "variant": variant, "number": f"{variant}_{i // CHUNK}", "hps": hps,
                            "seeds": chunk, "csv": csv, "prune_below": None, "root": root,
                            "gates": join(root, name, f"gates_{i // CHUNK}.csv")})
    return out


def run_jobs(args, jobs, epochs):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
        else [str(g) for g in range(torch.cuda.device_count())]
    slots = gpus[:args.max_parallel] or [None]
    running = {}
    while jobs or running:
        for slot in [i for i in range(len(slots)) if i not in running]:
            if not jobs:
                break
            job = jobs.pop(0)
            d = join(job["root"], job["dataset"])
            os.makedirs(join(d, "jobs"), exist_ok=True)
            path = join(d, "jobs", f"{job['number']}.json")
            with open(path, "w") as f:
                json.dump(job, f)
            env = dict(os.environ)
            if slots[slot] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slots[slot]
            log = open(join(d, "jobs", f"{job['number']}.log"), "a")
            cmd = [sys.executable, os.path.abspath(__file__), "--child", path, "--data-root", args.data_root,
                   "--epochs", str(epochs)]
            running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, job)
            print(f"  {time.strftime('%m-%d %H:%M')} {job['dataset']}/{job['number']} on GPU {slots[slot]}", flush=True)
        time.sleep(5)
        for slot, (proc, log, job) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[slot]
                state = "done" if proc.returncode == 0 else f"FAILED (exit code {proc.returncode}), see its log"
                print(f"  {job['dataset']}/{job['number']} {state}", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def collect(root, names, seeds):
    rows = []
    for name in names:
        runs = {}
        for variant in VARIANTS:
            parts = [gt.read_csv(join(root, name, f"{variant}_{i // CHUNK}.csv")) for i in range(0, len(seeds), CHUNK)]
            parts = [p for p in parts if p is not None]
            if parts:
                df = pd.concat(parts).drop_duplicates("seed").set_index("seed").sort_index()
                runs[variant] = df[df.index.isin(seeds)]
        row = {"dataset": name}
        for variant, df in runs.items():
            row[f"{variant}_seeds"] = len(df)
            row[f"{variant}_val"] = round(100 * df["val_f1"].mean(), 2)
            row[f"{variant}_test"] = round(100 * df["test_f1"].mean(), 2)
            row[f"{variant}_test_std"] = round(100 * df["test_f1"].std(), 2)
        if len(runs) == 2:
            both = runs["current"].index.intersection(runs["gate"].index)
            diff = 100 * (runs["gate"].loc[both, "test_f1"] - runs["current"].loc[both, "test_f1"])
            row["test_diff"] = round(diff.mean(), 2)
            row["test_diff_se"] = round(diff.std() / len(diff) ** 0.5, 2) if len(diff) > 1 else None
        gates = [join(root, name, f"gates_{i // CHUNK}.csv") for i in range(0, len(seeds), CHUNK)]
        gates = [pd.read_csv(p) for p in gates if os.path.exists(p)]
        if gates:
            g = pd.concat(gates).drop_duplicates(["seed", "layer"], keep="last")
            g = g[g["seed"].isin(seeds)]
            row["mean_gate_by_layer"] = " ".join(f"{v:.3f}" for v in g.groupby("layer")["gate"].mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(root, exist_ok=True)
    df.to_csv(join(root, "summary.csv"), index=False)
    print(df.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="The clique color with a learned gate at zero.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=gt.DATASETS)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=rh.EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="cut_ratio, seed 0, 15 epochs, results/clique_gate_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild summary.csv")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        run_child(args.child, args.data_root, args.epochs)
        return
    if args.smoke:
        root, names, seeds, epochs = RESULTS + "_smoke", SMOKE["datasets"], SMOKE["seeds"], SMOKE["epochs"]
    else:
        root, names, seeds, epochs = RESULTS, args.datasets, SEEDS, args.epochs
    if not args.collect:
        run_jobs(args, jobs_of(root, names, seeds), epochs)
    collect(root, names, seeds)


if __name__ == "__main__":
    main()
