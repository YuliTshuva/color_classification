"""
Yuli Tshuva.
run_toy.py - ours, GLASS and S2N on Dvora's 16 toy datasets (toy_data.py), each tuned on the one fixed
split (build_toy_splits.py), test reported for the config with the best validation.

Input: every method starts from the same node vectors, GLASS's self-supervised ones (GNNEmb.py, link
prediction from node ids, no labels), made per toy dataset in step 0 - GLASS's real-dataset recipe,
also S2N's input on the real datasets, and our glass_ft input.

Steps
  0. --embed: GNNEmb.py on each toy dataset (EMB_TRIALS Optuna trials, GLASS's default), saved as
     data/raw/toy/<family>/<base>/glass_embeddings.pth.
  1. Per method, per dataset, one Optuna study (TPE) on a time budget, the protocol of run_hpo_types:
     a trial is seeds 0-2, scored by mean validation micro-F1, median pruning on seed 0; the last
     --reserve hours run seeds 3-9 for the TOP trials (and the published configs); the winner is the
     one with the best mean validation over seeds 3-9; its test is the mean over seeds 0-9.
       ours   run_hpo_types' search (layer type ours/gat/gin/sage/sgc, then run_gnn_types' space of the
              benchmark the toy dataset is sized after); starts: that benchmark's paper, current and
              best-per-type configs (results/toy/starts_ours.json). Input switched to glass_ft.
       glass  glass_toy.py (GLASS's code); space: conv layers, dropout, aggr, pool, lr, batch, z_ratio,
              resi, jk; hidden 64 (the vectors' size); start ("paper"): GLASS's config for the benchmark.
       s2n    s2n_toy.py (S2N+0 rewritten from its code); model GCN or GCNII, their Optuna space
              (optuna_s2n_lr / optuna_s2n_gcn2_lr); starts: their GCNII ("paper") and GCN ("current")
              configs for the benchmark.
  2. --report: results/toy/table.csv, one row per dataset, winner test +- std per method.

Usage (server, project folder, venv active; CUDA_VISIBLE_DEVICES picks the GPUs):
  python run_toy.py --smoke && python run_toy.py --all
  python run_toy.py --report            # rebuild the table from what is there
A killed run resumes with the same command (each method keeps its deadline from its first launch).
Results: results/toy/emb/, results/toy/<method>/<dataset>/search/..., results/toy/<method>/final.csv,
results/toy/table.csv (smoke: results/toy_smoke/).
"""

# Imports
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution as Flt, IntDistribution as Int
from os.path import join, exists
import argparse
import json
import optuna
import os
import pandas as pd
import shutil
import subprocess
import sys
import time
import torch
import toy_data as td
import run_hpo_types as ht  # its imports apply the factored copies patches and the layer types
import run_gnn_types as gt
import run_hpo as rh
import run_hpo_cv as cv
import s2n_toy

RESULTS = join("results", "toy")
GLASS_DIR = join("external", "GLASS")
METHODS = ["s2n", "glass", "ours"]  # cheapest first
HOURS = {"s2n": 6, "glass": 16, "ours": 36}
RESERVE = {"s2n": 1, "glass": 3, "ours": 6}
CAP = {"s2n": 100, "glass": 100, "ours": 300}  # most trials per dataset (S2N's and GLASS's sweeps: 100)
PER_GPU = {"s2n": 2, "glass": 2, "ours": 1}  # jobs per GPU
EPOCHS = {"s2n": 100000, "glass": 300, "ours": cv.EPOCHS}  # caps; S2N's configs set its epochs
EMB_TRIALS = 100
# Datasets share each method's GPU time by these (rough cost), slowest first
SHARES = {"role_hpo_neuro": 14, "role_em_user": 12, "role_hpo_metab": 10, "glass_hpo_neuro": 8, "glass_em_user": 8,
          "glass_hpo_metab": 6, "role_ppi_bp": 6, "glass_ppi_bp": 4, "role_component": 3, "glass_component": 2,
          "role_coreness": 2, "role_cut_ratio": 2, "role_density": 2, "glass_coreness": 2, "glass_cut_ratio": 2,
          "glass_density": 2}
NAMES = sorted(td.IDS, key=lambda n: -SHARES[n])
SMOKE = {"datasets": ["role_density", "glass_density"], "cap": 3, "search": [0], "final": [1], "top": 1,
         "epochs": {"s2n": 15, "ours": 15, "glass": 300},  # GLASS scores only after 100 / num_div epochs
         "emb_trials": 2, "hours": 2.0}

GLASS_SPACE = {"conv_layer": Int(1, 3), "dropout": Flt(0.0, 0.5, step=0.1), "aggr": Cat(["mean", "sum", "gcn"]),
               "pool": Cat(["mean", "max", "sum", "size"]), "lr": Flt(1e-4, 1e-2, log=True),
               "batch": Cat([0.5, 1.0, 2.0]), "z_ratio": Flt(0.5, 1.0, step=0.05), "resi": Flt(0.1, 0.9, step=0.1),
               "jk": Cat([0, 1])}
S2N_SPACE = {"post_edge_normalize_arg_1": Flt(1.0, 4.0, step=0.25), "post_edge_normalize_arg_2": Flt(0.5, 2.0, step=0.5),
             "learning_rate": Flt(5e-4, 1e-2, log=True), "gradient_clip_val": Flt(0.0, 0.5, step=0.1),
             "weight_decay": Flt(1e-9, 1e-6, log=True), "dropout_channels": Flt(0.0, 0.5, step=0.1),
             "dropout_edges": Flt(0.0, 0.5, step=0.1), "num_layers": Int(1, 2)}
S2N_GCN2_SPACE = {"alpha": Flt(0.1, 0.9, step=0.1), "theta": Flt(0.1, 2.0, step=0.1),
                  "shared_weights": Cat([True, False])}


# ---------------------------------------------------------------------------
# Configs per method
# ---------------------------------------------------------------------------

def toy_input(hps):
    """Our hps with the GLASS vectors as the (trainable) input, as on the real datasets."""
    h = dict(hps)
    if h.get("node_input") != "glass_ft":
        h.update({"node_input": "glass_ft", "node_input_dim": None, "feature_norm": "standardize"})
    return h


def glass_config(base):
    import yaml
    with open(join(GLASS_DIR, "config", f"{base}.yml")) as f:
        return yaml.safe_load(f)


def glass_hps(base, p):
    cfg = glass_config(base)
    return {"hidden_dim": 64, "conv_layer": p["conv_layer"], "dropout": p["dropout"], "aggr": p["aggr"],
            "pool": p["pool"], "lr": p["lr"], "batch_size": max(1, round(cfg["batch_size"] * p["batch"])),
            "z_ratio": p["z_ratio"], "resi": p["resi"], "jk": p["jk"]}


def starts_of(method, name):
    """[{label, hps} or {label, type, params}]; label "paper"/"current" are kept to the final seeds."""
    base = td.base_of(name)
    if method == "ours":
        with open(join(RESULTS, "starts_ours.json")) as f:
            out = json.load(f)[base]
        return [{**s, "hps": toy_input(s["hps"])} for s in out]
    if method == "glass":  # GLASSTest's call: the yml, jk on (its default); hidden 64 for the vectors
        cfg = glass_config(base)
        return [{"label": "paper", "hps": {**{k: cfg[k] for k in ("conv_layer", "dropout", "aggr", "pool", "lr",
                                                                    "batch_size", "z_ratio", "resi")},
                                           "hidden_dim": 64, "jk": 1}}]
    return [{"label": "paper", "hps": s2n_toy.published(base, "gcn2")},
            {"label": "current", "hps": s2n_toy.published(base, "gcn")}]


def make_ask(method):
    def ask(study, name, banned):
        trial = study.ask()
        fixed = trial.user_attrs.get("fixed_index")
        if fixed is not None:
            return trial, None, starts_of(method, name)[fixed]["hps"]
        base = td.base_of(name)
        if method == "ours":
            kind = trial.suggest_categorical("type", gt.TYPES)
            params = {k: ht.suggest(trial, k, d) for k, d in gt.space_of(base, kind).items()}
            return trial, kind, toy_input(gt.trial_hps(base, kind, params))
        if method == "glass":
            kind = trial.suggest_categorical("type", ["glass"])
            params = {k: ht.suggest(trial, k, d) for k, d in GLASS_SPACE.items()}
            return trial, kind, glass_hps(base, params)
        kind = trial.suggest_categorical("type", ["gcn", "gcn2"])
        space = {**S2N_SPACE, **(S2N_GCN2_SPACE if kind == "gcn2" else {})}
        params = {k: ht.suggest(trial, k, d) for k, d in space.items()}
        hps = {**s2n_toy.published(base, kind), **params, "model": kind}
        return trial, kind, hps
    return ask


def use_method(method):
    """Point run_hpo_types' search, finals and summary at this method."""
    ht.starts_of = lambda name: starts_of(method, name)
    ht.ask = make_ask(method)
    ht.SHARES = SHARES
    base_job = ht.trial_job.__wrapped__ if hasattr(ht.trial_job, "__wrapped__") else ht.trial_job

    def trial_job(root, name, t, seeds, step, prune=None):
        jb = base_job(root, name, t, seeds, step, prune)
        jb.update({"method": method, "csv": os.path.abspath(jb["csv"])})
        return jb
    trial_job.__wrapped__ = base_job
    ht.trial_job = trial_job


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def visible_gpus():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return [g.strip() for g in visible.split(",") if g.strip()]
    return [str(g) for g in range(torch.cuda.device_count())]


class Runner(ht.Runner):
    """run_hpo_types' runner with several jobs per GPU, each job a child of this file."""

    def __init__(self, args, per_gpu):
        super().__init__(args)
        self.slots = [g for g in visible_gpus() for _ in range(per_gpu)] or [None]

    def launch(self, slot, jb, epochs):
        d = jb["dir"]
        for sub in ("jobs", "logs"):
            os.makedirs(join(d, sub), exist_ok=True)
        path = join(d, "jobs", f"{jb['number']}_{jb['step']}.json")
        with open(path, "w") as f:
            json.dump({k: v for k, v in jb.items() if k != "trial"}, f)
        env = dict(os.environ)
        if self.slots[slot] is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.slots[slot]
        log = open(join(d, "logs", f"{jb['number']}_{jb['step']}.log"), "a")
        cmd = [sys.executable, os.path.abspath(__file__), "--child", os.path.abspath(path),
               "--data-root", os.path.abspath(self.args.data_root), "--epochs", str(epochs)]
        self.running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, jb,
                              time.time())
        print(f"  {time.strftime('%m-%d %H:%M')} {jb['method']} {jb['step']} {jb['dataset']} {jb['number']} "
              f"({jb['label']}) on GPU {self.slots[slot]}", flush=True)


def run_child(job_path, data_root, epochs):
    with open(job_path) as f:
        method = json.load(f)["method"]
    toy_root = join(data_root, "toy")
    if method == "ours":
        load, split = rh.load_dataset, rh.glass_split
        rh.load_dataset = lambda n, root: td.load_for_ours(n, root) if td.is_toy(n) else load(n, root)
        # The fixed split of the files; the base name for its benchmark-specific settings (GLASS's stop rule)
        rh.glass_split = lambda prep, n, seed: {**prep, "name": td.base_of(n)} if td.is_toy(n) else split(prep, n, seed)
        rh.run_trial(job_path, data_root, epochs)
    elif method == "glass":
        here = os.path.dirname(os.path.abspath(__file__))
        subprocess.run([sys.executable, join(here, "glass_toy.py"), "trial", job_path, toy_root, str(epochs)],
                       cwd=join(here, GLASS_DIR), check=True)
    else:
        s2n_toy.run_trial(job_path, toy_root, epochs)


def run_method(method, args, names, cfg, root, hours, reserve, epochs):
    use_method(method)
    studies = ht.load_studies(root, names)
    runner = Runner(args, PER_GPU[method])
    if not args.collect:
        end = ht.end_time(root, hours)
        search_end = end - 3600 * reserve
        print(f"[{method}] ends {time.strftime('%m-%d %H:%M', time.localtime(end))}; no new trial after "
              f"{time.strftime('%m-%d %H:%M', time.localtime(search_end))}", flush=True)
        ht.search(runner, root, names, cfg, studies, search_end, epochs)
        jobs = ht.final_jobs(root, names, cfg, studies)
        runner.loop(lambda: jobs.pop(0) if jobs else None, lambda *a: None, epochs)
    ht.collect(root, names, cfg, studies)
    return runner.failed


# ---------------------------------------------------------------------------
# Step 0: GLASS's self-supervised vectors
# ---------------------------------------------------------------------------

def emb_done(name, toy_root, n_trials):
    path = join(td.dir_of(name, toy_root), td.EMB_DONE)
    if not exists(path):
        return False
    with open(path) as f:
        return int(f.read().strip() or 0) >= n_trials


def run_embed(names, toy_root, out_root, n_trials):
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir, logs = os.path.abspath(join(out_root, "emb")), join(out_root, "emb", "logs")
    os.makedirs(logs, exist_ok=True)
    todo = [n for n in names if not emb_done(n, toy_root, n_trials)]
    slots, running, failed = visible_gpus() or [None], {}, 0
    print(f"[embed] {len(todo)} datasets, {n_trials} GNNEmb trials each", flush=True)
    while todo or running:
        for slot in [i for i in range(len(slots)) if i not in running]:
            if not todo:
                break
            n = todo.pop(0)
            env = dict(os.environ)
            if slots[slot] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slots[slot]
            log = open(join(logs, f"{n}.log"), "w")
            cmd = [sys.executable, join(here, "glass_toy.py"), "emb", n, os.path.abspath(toy_root), out_dir,
                   str(n_trials)]
            running[slot] = (subprocess.Popen(cmd, env=env, cwd=join(here, GLASS_DIR), stdout=log,
                                              stderr=subprocess.STDOUT), log, n)
            print(f"  {time.strftime('%m-%d %H:%M')} embed {n} on GPU {slots[slot]}", flush=True)
        time.sleep(5)
        for slot, (proc, log, n) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            src = join(out_dir, f"{n}_64.pt")
            if proc.returncode != 0 or not exists(src):
                failed += 1
                print(f"  FAILED embed {n} - see {join(logs, n + '.log')}", flush=True)
                continue
            d = td.dir_of(n, toy_root)
            shutil.copy(src, join(d, td.EMB_FILE))
            with open(join(d, td.EMB_DONE), "w") as f:
                f.write(str(n_trials))
            print(f"  done embed {n}", flush=True)
    return failed


# ---------------------------------------------------------------------------
# Step 2: the table
# ---------------------------------------------------------------------------

def report(root):
    rows = {n: {"dataset": n, "family": td.family_of(n), "base": td.base_of(n)} for n in td.IDS}
    for m in METHODS:
        path = join(root, m, "final.csv")
        if not exists(path):
            continue
        for _, r in pd.read_csv(path).iterrows():
            if r["dataset"] in rows:
                rows[r["dataset"]].update({f"{m}_test": r.get("winner_test"), f"{m}_std": r.get("winner_test_std"),
                                           f"{m}_val": r.get("winner_val"), f"{m}_type": r.get("winner_type"),
                                           f"{m}_paper_test": r.get("paper_test"), f"{m}_trials": r.get("trials")})
    table = pd.DataFrame(list(rows.values()))
    table.to_csv(join(root, "table.csv"), index=False)
    cols = ["dataset"] + [c for m in METHODS for c in (f"{m}_test", f"{m}_std") if c in table]
    print(table.reindex(columns=cols).to_string(index=False), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description="Ours, GLASS and S2N on the toy datasets.")
    parser.add_argument("--all", action="store_true", help="--embed, then every method, then --report")
    parser.add_argument("--embed", action="store_true", help="Step 0 only")
    parser.add_argument("--method", choices=METHODS, help="Step 1 for this method only")
    parser.add_argument("--report", action="store_true", help="Only rebuild the table")
    parser.add_argument("--collect", action="store_true", help="With --method/--all: only rebuild the summaries")
    parser.add_argument("--smoke", action="store_true", help="Everything on two small datasets, results/toy_smoke/")
    parser.add_argument("--hours", type=float, help="With --method: budget (default HOURS)")
    parser.add_argument("--max-parallel", type=int, default=64, help="Unused (slots = GPUs x PER_GPU)")
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        run_child(args.child, args.data_root, args.epochs)
        return
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    toy_root = join(args.data_root, "toy")
    if args.smoke:
        root, names = RESULTS + "_smoke", SMOKE["datasets"]
        cfg = {"cap": SMOKE["cap"], "search": SMOKE["search"], "final": SMOKE["final"], "top": SMOKE["top"]}
        os.makedirs(root, exist_ok=True)
        failed = 0
        # Vectors from 2 trials, with no done mark: the full run makes them again
        if not all(exists(join(td.dir_of(n, toy_root), td.EMB_FILE)) for n in names):
            failed += run_embed(names, toy_root, root, SMOKE["emb_trials"])
        for m in METHODS:
            failed += run_method(m, args, names, cfg, join(root, m), SMOKE["hours"], 0.0,
                                 min(SMOKE["epochs"][m], EPOCHS[m]))
        table = report(root).set_index("dataset").loc[names]
        ok = failed == 0 and all(f"{m}_test" in table and table[f"{m}_test"].notna().all() for m in METHODS)
        print("SMOKE PASSED" if ok else f"SMOKE FAILED ({failed} jobs failed)", flush=True)
        sys.exit(0 if ok else 1)
    cfg = {"cap": None, "search": ht.SEARCH_SEEDS, "final": ht.FINAL_SEEDS, "top": ht.TOP}
    if args.report:
        report(RESULTS)
        return
    if args.embed or args.all:
        if run_embed(NAMES, toy_root, RESULTS, EMB_TRIALS):
            sys.exit("embedding failed; rerun the same command")
        if args.embed:
            return
    for m in (METHODS if args.all else [args.method]):
        hours = args.hours if (args.hours and not args.all) else HOURS[m]
        run_method(m, args, NAMES, {**cfg, "cap": CAP[m]}, join(RESULTS, m), hours, RESERVE[m],
                   args.epochs or EPOCHS[m])
    report(RESULTS)


if __name__ == "__main__":
    main()
