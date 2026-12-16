"""
Yuli Tshuva.
run_arch_check.py - why is em_user's one-coloring config (report 11, "Copies, one
coloring": I_O with copies, 69.0) so far below run_edge_colors_copies' winner (86.9)?
Start from the one-coloring config (results/coloring_check/em_user) and move the model
toward the 86.9 one, one part at a time. The training is left as is; so is the coloring.
  size : 1 layer of 128 (was 3 of 32)
  agg  : gcn aggregation (was sum)
  pool : mean pooling (was gated attention)
  all  : the three together
10 seeds (0-9) each. The base (no change) is results/coloring_check/em_user, not rerun.
glass_select is on: each run also records test_f1_glass, the test score GLASS's selection
would report (the best test among epochs tied on validation). It is for comparison only;
test_f1 and training are unchanged.

Each variant is split into seed chunks; one chunk is one child process on one GPU
(run_hpo_copies.py --run-trial, so the factored copies patches apply), with its own CSV.
Resuming: rerun the same command, only missing seeds are trained.

Usage (server, in cc/ with the venv active):
  python run_arch_check.py --smoke                 # 1 seed, 15 epochs, results/arch_check_smoke/
  python run_arch_check.py --max-parallel 4
  python run_arch_check.py --collect               # summary.csv only

Results (results/arch_check/):
  em_user/<variant>/seeds_<a>-<b>.csv  <- one row per seed
  em_user/logs/, jobs/
  summary.csv      <- per variant: val / test / train mean +- std, and test_glass (GLASS's selection)
"""

# Imports
import run_hpo_copies  # noqa: F401 - the children run it; checks it is there
from train08 import EPOCHS
from os.path import join
import argparse
import copy
import json
import os
import pandas as pd
import subprocess
import sys
import time
import torch

DATASET = "em_user"
BASE = join("results", "coloring_check", DATASET)
RESULTS = join("results", "arch_check")
SEEDS = list(range(10))
CHUNK = 5  # seeds per child
SECONDS_PER_SEED = 350  # the base's mean, for the ordering and the estimate only
SIZE = {"gnn_embedding_dim": 128, "gnn_hidden_dim": 128, "k_gnn_layers": 1}
AGG = {"graph_agg": "gcn"}
POOL = {"readout": "mean"}
VARIANTS = {"size": SIZE, "agg": AGG, "pool": POOL, "all": {**SIZE, **AGG, **POOL}}


def base_hps():
    """The one-coloring config, exactly as coloring_check ran it."""
    with open(join(BASE, "jobs", "seeds_0-4.json")) as f:
        return json.load(f)["hps"]


def plan(args, root):
    """[(dataset, label, seeds, job_path, log_path)] for every chunk with missing seeds."""
    seeds = SEEDS[:1] if args.smoke else SEEDS
    d = join(root, DATASET)
    os.makedirs(join(d, "jobs"), exist_ok=True)
    os.makedirs(join(d, "logs"), exist_ok=True)
    jobs = []
    for label, change in VARIANTS.items():
        hps = {**copy.deepcopy(base_hps()), **change, "glass_select": True}
        os.makedirs(join(d, label), exist_ok=True)
        for i in range(0, len(seeds), CHUNK):
            part = seeds[i:i + CHUNK]
            tag = f"seeds_{part[0]}-{part[-1]}"
            csv = join(d, label, f"{tag}.csv")
            if os.path.exists(csv):
                df = pd.read_csv(csv, on_bad_lines="skip").dropna(subset=["seed", "val_f1"])
                if set(part) <= set(df["seed"].astype(int)):
                    continue
            job_path = join(d, "jobs", f"{label}_{tag}.json")
            with open(job_path, "w") as f:
                json.dump({"dataset": DATASET, "number": label, "hps": hps, "seeds": part, "csv": csv,
                           "prune_below": None}, f)
            jobs.append((DATASET, label, part, job_path, join(d, "logs", f"{label}_{tag}.log")))
    return jobs


def run_all(args, root, epochs):
    jobs = plan(args, root)
    n_gpus = torch.cuda.device_count()
    slots = [str(g) for g in range(n_gpus)][:args.max_parallel] or [None]
    n_seeds = sum(len(j[2]) for j in jobs)
    print(f"{len(jobs)} chunk(s) to run, {len(slots)} at a time, ~{n_seeds * SECONDS_PER_SEED / 3600:.1f} GPU-hours",
          flush=True)
    running, failed = {}, []
    while jobs or running:
        for slot in [i for i in range(len(slots)) if i not in running]:
            if not jobs:
                break
            name, label, part, job_path, log_path = jobs.pop(0)
            env = dict(os.environ)
            if slots[slot] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slots[slot]
            log = open(log_path, "a")
            cmd = [sys.executable, os.path.abspath(run_hpo_copies.__file__), "--run-trial", job_path,
                   "--data-root", args.data_root, "--epochs", str(epochs)]
            running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log,
                             f"{name} {label} seeds {part[0]}-{part[-1]}")
            print(f"  start {running[slot][2]} on GPU {slots[slot]}", flush=True)
        time.sleep(5)
        for slot, (proc, log, what) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            if proc.returncode != 0:
                failed.append(what)
                print(f"  FAILED {what} (exit {proc.returncode}) - see its log", flush=True)
            else:
                print(f"  done {what}", flush=True)
    if failed:
        print(f"{len(failed)} chunk(s) failed: {failed}; rerun the same command to retry")
    collect(root)


def read_seeds(paths):
    parts = [pd.read_csv(p, on_bad_lines="skip") for p in paths if os.path.exists(p)]
    if not parts:
        return None
    df = pd.concat(parts).dropna(subset=["seed", "val_f1", "test_f1"])
    df["seed"] = df["seed"].astype(int)
    return df[df["seed"].isin(SEEDS)].drop_duplicates("seed", keep="last")


def seed_csvs(d):
    return [join(d, f) for f in sorted(os.listdir(d)) if f.startswith("seeds_") and f.endswith(".csv")] \
        if os.path.isdir(d) else []


def collect(root):
    sources = {"base": seed_csvs(BASE)}
    for label in VARIANTS:
        sources[label] = seed_csvs(join(root, DATASET, label))
    rows = []
    for label, paths in sources.items():
        df = read_seeds(paths)
        if df is None or df.empty:
            continue
        rows.append({"dataset": DATASET, "variant": label, "n_seeds": len(df),
                     "oom": bool((df["val_f1"] < 0).any()),
                     **{f"{k}_{s}": round(100 * getattr(df[f"{k}_f1"], s)(), 2)
                        for k in ("val", "test", "train") for s in ("mean", "std")},
                     **({f"test_glass_{s}": round(100 * getattr(df["test_f1_glass"], s)(), 2) for s in ("mean", "std")}
                        if "test_f1_glass" in df else {}),
                     "seconds_mean": round(df["seconds"].mean(), 1)})
    if not rows:
        return
    summary = pd.DataFrame(rows)
    summary.to_csv(join(root, "summary.csv"), index=False)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="em_user's one-coloring config moved toward the 86.9 model.")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="1 seed, 15 epochs, into results/arch_check_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild summary.csv")
    args = parser.parse_args()
    root = RESULTS + ("_smoke" if args.smoke else "")
    if args.collect:
        collect(root)
    else:
        run_all(args, root, 15 if args.smoke else args.epochs)


if __name__ == "__main__":
    main()
