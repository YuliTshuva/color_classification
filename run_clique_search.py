"""
Yuli Tshuva.
run_clique_search.py - can the clique color, behind a learned gate that starts at zero, improve
the configurations we report in the paper? One run that fills a time budget (default 22 hours).

The gate: our model has two edge colors, I (inside a subgraph) and O (all other edges). A third
color C (every pair of members of one subgraph) is added; in every GNN layer its messages are
multiplied by a learned scalar g that starts at 0. Each color is averaged on its own, so at g = 0
the model is exactly the paper's model (checked to the last digit). g has no weight decay.

Per dataset, the start is our current configuration (CURRENT). Two ways to add the clique:
  finetune  train the current configuration as it is (the "base" model, saved), then add the gated
            clique and keep training from the base's trained weights
  scratch   train the current configuration with the gated clique from the start
The search (one Optuna study per dataset, TPE) picks
  mode          finetune / scratch
  gate_lr_mult  the gate's learning rate over the model's, 1-100 (log): from 0 it grows by about
                one learning rate per step, so at x1 it may stay near 0
  gate_shared   one gate for all the layers, or one per layer
  ft_lr_factor  finetune only: the continued training's learning rate over the original, 0.1-1 (log)
Everything else stays as in the current configuration.

Steps
  1. Base: the current configuration on CV runs 0-19 and test seeds 0-9 (models saved, for the
     finetune trials; their scores are the current configuration's scores, same code, paired).
  2. Search: a trial is run_hpo_cv's 10 CV runs (GLASS's train + val in 5 folds, twice; run k:
     repeat k // 5, fold k % 5, seed k), scored by mean validation micro-F1. Median pruning on run 0
     after 10 trials. Datasets share the GPU time by SHARES.
  3. Final (the last --reserve hours): each dataset's best trial on fresh runs 10-19 (folds no search
     has used) and on test seeds 0-9 of GLASS's split. "adopt" when its mean paired fresh difference
     to the base is above the difference's standard error. The test is never used to choose.

Usage (server, in cc/ with the venv active):
  python run_clique_search.py --smoke --max-parallel 3                 # cut_ratio, results/clique_search_smoke/
  CUDA_VISIBLE_DEVICES=0,1,2 python run_clique_search.py --hours 22 --max-parallel 3
  python run_clique_search.py --collect
The first launch fixes the end time (deadline.json); rerun the same command to resume.

Results (results/clique_search/): <dataset>/base/{models/, cv_*.csv, test_*.csv}, <dataset>/gate/
{study.log, trials/, jobs/, logs/, gates/}, <dataset>/final/{fresh_*.csv, test_*.csv},
trials.csv (every trial), final.csv (per dataset: base vs best trial on CV, fresh runs and test).
"""

# Imports
import run_gnn_types as gt  # its imports apply the factored copies patches
import run_hpo_cv as cv
import run_hpo as rh
import copies_factored as cf
import run_gpen_compare as rgc
from models import RGCNLayer
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution
from os.path import join, exists
import argparse
import json
import optuna
import os
import pandas as pd
import subprocess
import sys
import time
import torch
import torch.nn as nn

RESULTS = join("results", "clique_search")
SETUP = "gate"
DATASETS = ["hpo_neuro", "em_user", "hpo_metab", "density", "cut_ratio", "coreness", "ppi_bp"]  # slowest first
SHARES = {"hpo_neuro": 30, "em_user": 20, "hpo_metab": 18, "density": 8, "cut_ratio": 9, "coreness": 8, "ppi_bp": 7}
CAP = 100  # most trials per dataset
MAX_OOM = 3  # a dataset with this many out-of-memory trials stops searching
CV_RUNS, FRESH_RUNS, TEST_SEEDS = list(range(10)), list(range(10, 20)), list(range(10))
CHUNK = 5  # runs per base / final job
SPACE = {"mode": Cat(["finetune", "scratch"]),
         "gate_lr_mult": FloatDistribution(1.0, 100.0, log=True),
         "gate_shared": Cat([False, True])}
FT_SPACE = {"ft_lr_factor": FloatDistribution(0.1, 1.0, log=True)}
STARTS = [{"mode": "finetune", "gate_lr_mult": 10.0, "gate_shared": False, "ft_lr_factor": 0.3},
          {"mode": "scratch", "gate_lr_mult": 10.0, "gate_shared": False}]
SMOKE = {"datasets": ["cut_ratio"], "cap": 2, "cv": [0, 1], "fresh": [10], "test": [0], "epochs": 15}
DONE_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def current_hps(name):
    """Our configuration now: run_gnn_types' (hpo_cv / cv_select), density from the paper's search."""
    if name == "density":
        with open(join("results", "hpo", "density", "colors_fair", "jobs", "266_trial.json")) as f:
            return json.load(f)["hps"]
    return gt.current(name)[0]


def trial_hps(name, p):
    hps = dict(current_hps(name))
    hps["coloring"] = [list(c) for c in hps["coloring"]] + [["C"]]
    hps.update({"clique_gate": True, "clique_mode": p["mode"], "gate_lr_mult": p["gate_lr_mult"],
                "gate_shared": p["gate_shared"]})
    if p["mode"] == "finetune":
        hps["ft_lr_factor"] = p["ft_lr_factor"]
    return hps


# ---------------------------------------------------------------------------
# The gate and the finetune (applied in the child processes)
# ---------------------------------------------------------------------------

JOB = {}  # the child's job
STATE = {"load": None, "modules": None, "gnn": None}


def add_gate(gnn, rel, shared):
    """Every RGCNLayer of gnn gets a gate on relation rel, at zero (one gate for all when shared)."""
    gate = None
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.weight_raw = layer._parameters.pop("weight")  # the per-color weights
            g = gate if gate is not None else nn.Parameter(torch.zeros(1))
            g.no_decay = True
            layer.clique_gate = g
            layer.clique_rel = rel
            if shared:
                gate = g
    return gnn


def gated_weight(layer):
    """The layer's weights with the clique color's matrix times its gate."""
    w, r = layer.weight_raw, layer.clique_rel
    ones = torch.ones(w.size(0), device=w.device, dtype=w.dtype)
    return w * torch.cat([ones[:r], layer.clique_gate, ones[r + 1:]]).view(-1, 1, 1)


def load_base(modules, path):
    """Copy the base model into modules: same names, except weight -> weight_raw (one more color, C,
    which keeps its fresh start) and the gates (which stay at 0)."""
    saved = torch.load(path, map_location="cpu")
    assert set(saved) == set(modules), (set(saved), set(modules))
    with torch.no_grad():
        for name, m in modules.items():
            live = m.state_dict()
            wanted = {k.replace("weight_raw", "weight") for k in live if not k.endswith("clique_gate")}
            assert wanted == set(saved[name]), (name, wanted ^ set(saved[name]))
            for k, v in live.items():
                if k.endswith("clique_gate"):
                    continue
                src = saved[name][k.replace("weight_raw", "weight")]
                if src.shape == v.shape:
                    v.copy_(src)
                elif k.endswith("weight_raw") and v.shape[0] == src.shape[0] + 1 and v.shape[1:] == src.shape[1:]:
                    v[:-1].copy_(src)
                else:
                    raise ValueError(f"{name}.{k}: base {tuple(src.shape)}, model {tuple(v.shape)}")


def patch_child():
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
            add_gate(gnn, colors.index(["C"]), hps.get("gate_shared", False))
        STATE["gnn"] = gnn
        return gnn

    def adamw(params, **kwargs):
        """Called once by run_gpen_compare.train, after its modules exist: keep them, load the base
        into them for a finetune, and give the gates their own group (no decay, own learning rate)."""
        modules = sys._getframe(1).f_locals.get("modules")
        if not isinstance(modules, dict):  # not train's optimizer
            return inner_adamw(params, **kwargs)
        STATE["modules"] = modules
        if STATE["load"] is not None:
            load_base(modules, STATE["load"])
        hps = cf._run["hps"] or {}
        params = list(params)
        gates = [p for p in params if getattr(p, "no_decay", False)]
        rest = [p for p in params if not getattr(p, "no_decay", False)]
        groups = [{"params": rest}]
        if gates:
            groups.append({"params": gates, "weight_decay": 0.0, "lr": kwargs["lr"] * hps.get("gate_lr_mult", 1.0)})
        return inner_adamw(groups, **kwargs)

    def train(split, hps, epochs, seed):
        kind = "test" if JOB["step"] in ("base_test", "test") else "cv"
        base = join(JOB["base_models"], f"{kind}_{seed}.pt")
        STATE["load"] = None
        if hps.get("clique_mode") == "finetune":
            if not exists(base):
                raise RuntimeError(f"no base model {base}")
            STATE["load"] = base
            hps = {**hps, "lr": hps["lr"] * hps["ft_lr_factor"]}
        res = inner_train(split, hps, epochs=epochs, seed=seed)
        if JOB["step"].startswith("base"):
            os.makedirs(JOB["base_models"], exist_ok=True)
            torch.save({n: {k: v.detach().cpu() for k, v in m.state_dict().items()}
                        for n, m in STATE["modules"].items()}, base)
        if hps.get("clique_gate"):
            gates = [round(m.clique_gate.item(), 4) for m in STATE["gnn"].modules() if isinstance(m, RGCNLayer)]
            print(f"  run {seed}: final gates {gates}", flush=True)
            new = not exists(JOB["gates"])
            os.makedirs(os.path.dirname(JOB["gates"]), exist_ok=True)
            with open(JOB["gates"], "a") as f:
                if new:
                    f.write("seed,layer,gate\n")
                f.writelines(f"{seed},{i},{g}\n" for i, g in enumerate(gates))
        return res

    RGCNLayer.forward, rgc.RGCN, rh.train, torch.optim.AdamW = forward, rgcn, train, adamw


def run_child(job_path, data_root, epochs):
    with open(job_path) as f:
        JOB.update(json.load(f))
    patch_child()
    if JOB["step"] not in ("base_test", "test"):
        rh.glass_split = cv.fold_split
    rh.run_trial(job_path, data_root, epochs)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def base_csv(root, name, kind, i):
    return join(root, name, "base", f"{kind}_{i}.csv")


def final_csv(root, name, kind, i):
    return join(root, name, "final", f"{kind}_{i}.csv")


def chunks(runs):
    return [(i, runs[j:j + CHUNK]) for i, j in enumerate(range(0, len(runs), CHUNK))]


def rows(paths, runs):
    """The rows of these CSVs for these runs (OOM rows dropped), indexed by run, or None."""
    df = gt.read_csv(paths[0]) if len(paths) == 1 else cv.cvs.seeds_of(paths)
    if df is None:
        return None
    df = df[df["seed"].isin(runs) & (df["val_f1"] >= 0)].set_index("seed").sort_index()
    return df if len(df) else None


def has_runs(paths, runs):
    df = cv.cvs.seeds_of(paths)
    return df is not None and set(runs) <= set(df["seed"])


def base_ready(root, name, kind, runs):
    paths = [base_csv(root, name, kind, i) for i, _ in chunks(runs)]
    models = join(root, name, "base", "models")
    return has_runs(paths, runs) and all(exists(join(models, f"{'test' if kind == 'test' else 'cv'}_{s}.pt"))
                                         for s in runs)


def job(root, name, step, number, hps, runs, csv, prune=None):
    d = join(root, name, SETUP)
    return {"step": step, "dataset": name, "number": number, "hps": hps, "seeds": runs, "csv": csv,
            "prune_below": prune, "base_models": join(root, name, "base", "models"),
            "gates": join(d, "gates", f"{step}_{number}.csv"), "dir": d}


def base_jobs(root, names, cfg, kinds):
    out = []
    for kind in kinds:
        runs = cfg["test"] if kind == "test" else cfg["cv"] if kind == "cv" else cfg["fresh"]
        for name in names:
            for i, part in chunks(runs):
                csv = base_csv(root, name, kind, i)
                if not has_runs([csv], part):
                    out.append(job(root, name, "base_test" if kind == "test" else "base_cv", f"{kind}_{i}",
                                   {**current_hps(name), "save_base": True}, part, csv))
    return out


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class Runner:
    """Runs jobs on the GPU slots, one per slot."""

    def __init__(self, args):
        self.args, self.running, self.failed = args, {}, 0
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
            else [str(g) for g in range(torch.cuda.device_count())]
        self.slots = gpus[:args.max_parallel] or [None]

    def launch(self, slot, jb, epochs):
        for sub in ("jobs", "logs"):
            os.makedirs(join(jb["dir"], sub), exist_ok=True)
        os.makedirs(os.path.dirname(jb["csv"]), exist_ok=True)
        path = join(jb["dir"], "jobs", f"{jb['step']}_{jb['number']}.json")
        with open(path, "w") as f:
            json.dump({k: v for k, v in jb.items() if k != "trial"}, f)
        env = dict(os.environ)
        if self.slots[slot] is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.slots[slot]
        log = open(join(jb["dir"], "logs", f"{jb['step']}_{jb['number']}.log"), "a")
        cmd = [sys.executable, os.path.abspath(__file__), "--child", path, "--data-root", self.args.data_root,
               "--epochs", str(epochs)]
        self.running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, jb,
                              time.time())
        print(f"  {time.strftime('%m-%d %H:%M')} {jb['step']} {jb['dataset']} {jb['number']} on GPU "
              f"{self.slots[slot]}", flush=True)

    def loop(self, next_job, on_done, epochs):
        """Keep the slots busy with next_job() until it gives None and nothing runs."""
        while True:
            for slot in [i for i in range(len(self.slots)) if i not in self.running]:
                jb = next_job()
                if jb is None:
                    break
                self.launch(slot, jb, epochs)
            if not self.running:
                return
            time.sleep(5)
            for slot, (proc, log, jb, start) in list(self.running.items()):
                if proc.poll() is not None:
                    log.close()
                    del self.running[slot]
                    if proc.returncode != 0:
                        self.failed += 1
                        print(f"  FAILED {jb['step']} {jb['dataset']} {jb['number']} (exit code {proc.returncode})"
                              f" - see its log", flush=True)
                    on_done(jb, proc.returncode != 0, time.time() - start)


def load_studies(root, names):
    out = {}
    for name in names:
        d = join(root, name, SETUP)
        os.makedirs(join(d, "trials"), exist_ok=True)
        sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, group=True, constant_liar=True,
                                             n_startup_trials=8)
        study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"{name}_{SETUP}",
                                    storage=rh.make_storage(join(d, "study.log")), load_if_exists=True)
        if not study.get_trials(deepcopy=False):
            for p in STARTS:
                study.enqueue_trial(p)
        out[name] = study
    return out


def n_oom(study):
    return sum(1 for t in study.get_trials(deepcopy=False) if t.user_attrs.get("oom"))


def started(study):
    return len(study.get_trials(deepcopy=False, states=DONE_STATES + (optuna.trial.TrialState.RUNNING,)))


def best_trial(study):
    done = [t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
            if not t.user_attrs.get("oom")]
    return max(done, key=lambda t: (t.value, -t.number)) if done else None


def search_and_bases(runner, root, names, cfg, studies, search_end, epochs):
    """Step 1 and 2 together: the CV bases first; then search trials (a dataset only once its CV
    bases are done); the fresh and test bases when no trial may start."""
    first = base_jobs(root, names, cfg, ["cv"])
    later = base_jobs(root, names, cfg, ["fresh", "test"])
    used = {n: 0.0 for n in names}  # search GPU seconds so far
    for n in names:
        for t in studies[n].get_trials(deepcopy=False):
            df = gt.read_csv(rh.trial_csv(root, n, SETUP, t.number))
            used[n] += 0.0 if df is None else float(df["seconds"].sum())
    orphans = [(n, t) for n, st in studies.items()
               for t in st.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING])]
    stopped = set()

    def trial_job(n, t, prune):
        jb = job(root, n, "trial", t.number, t.user_attrs["hps"], cfg["cv"], rh.trial_csv(root, n, SETUP, t.number),
                 prune)
        jb["trial"] = t
        return jb

    def open_names():
        out = []
        for n in names:
            if n_oom(studies[n]) >= MAX_OOM:
                if n not in stopped:
                    stopped.add(n)
                    print(f"  STOPPED {n}: {MAX_OOM} trials out of memory", flush=True)
                continue
            if started(studies[n]) < cfg["cap"] and base_ready(root, n, "cv", cfg["cv"]):
                out.append(n)
        return out

    def next_job():
        if first:
            return first.pop(0)
        if time.time() < search_end:
            if orphans:
                n, t = orphans.pop(0)
                return trial_job(n, t, None)
            todo = open_names()
            if todo:
                busy = {n: sum(time.time() - s for _, _, j, s in runner.running.values()
                               if j["dataset"] == n and j["step"] == "trial") for n in names}
                n = min(todo, key=lambda n: (used[n] + busy[n]) / SHARES.get(n, 1))
                trial = studies[n].ask(SPACE)
                if trial.params["mode"] == "finetune":
                    trial.suggest_float("ft_lr_factor", 0.1, 1.0, log=True)
                trial.set_user_attr("hps", trial_hps(n, trial.params))
                frozen = studies[n].get_trials(deepcopy=False)[trial.number]
                return trial_job(n, frozen, rh.prune_threshold(studies[n]))
            if any(j["step"] == "base_cv" for _, _, j, _ in runner.running.values()):
                return None  # wait: a dataset opens when its CV bases finish
        return later.pop(0) if later else None

    def on_done(jb, crashed, seconds):
        if jb["step"] != "trial":
            return
        n = jb["dataset"]
        outcome = rh.finish_trial(studies[n], root, n, SETUP, jb["trial"], len(cfg["cv"]), crashed)
        used[n] += seconds
        print(f"  done {n} trial {jb['number']}: {outcome}", flush=True)

    runner.loop(next_job, on_done, epochs)


def final_jobs(root, names, cfg, studies):
    out = []
    for kind, runs in (("fresh", cfg["fresh"]), ("test", cfg["test"])):
        for name in names:
            t = best_trial(studies[name])
            if t is None:
                continue
            for i, part in chunks(runs):
                csv = final_csv(root, name, kind, i)
                if not has_runs([csv], part):
                    out.append(job(root, name, "test" if kind == "test" else "fresh", f"{kind}_{i}",
                                   t.user_attrs["hps"], part, csv))
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def stats(df):
    return (None, None) if df is None else (round(100 * df.mean(), 2), round(100 * df.std(), 2))


def collect(root, names, cfg, studies):
    trial_rows, final_rows = [], []
    for name in names:
        st = studies[name]
        for t in st.get_trials(deepcopy=False):
            trial_rows.append({"dataset": name, "trial": t.number, "state": t.state.name, "oom": t.user_attrs.get("oom"),
                               "cv_mean": None if t.value is None else round(100 * t.value, 2), **t.params})
        get = {kind: rows([base_csv(root, name, kind, i) for i, _ in chunks(runs)], runs)
               for kind, runs in (("cv", cfg["cv"]), ("fresh", cfg["fresh"]), ("test", cfg["test"]))}
        t = best_trial(st)
        row = {"dataset": name, "trials": len([x for x in st.get_trials(deepcopy=False) if x.state in DONE_STATES]),
               "base_cv": stats(None if get["cv"] is None else get["cv"]["val_f1"])[0],
               "base_fresh": stats(None if get["fresh"] is None else get["fresh"]["val_f1"])[0]}
        row["base_test"], row["base_test_std"] = stats(None if get["test"] is None else get["test"]["test_f1"])
        if t is not None:
            row.update({"best_trial": t.number, "best_cv": round(100 * t.value, 2), **t.params})
            fresh = rows([final_csv(root, name, "fresh", i) for i, _ in chunks(cfg["fresh"])], cfg["fresh"])
            test = rows([final_csv(root, name, "test", i) for i, _ in chunks(cfg["test"])], cfg["test"])
            if fresh is not None:
                row["best_fresh"] = stats(fresh["val_f1"])[0]
                if get["fresh"] is not None:
                    both = fresh.index.intersection(get["fresh"].index)
                    diff = 100 * (fresh.loc[both, "val_f1"] - get["fresh"].loc[both, "val_f1"])
                    row["fresh_diff"] = round(diff.mean(), 2)
                    row["fresh_diff_se"] = round(diff.std() / len(diff) ** 0.5, 2) if len(diff) > 1 else None
                    row["adopt"] = None if row["fresh_diff_se"] is None else bool(row["fresh_diff"] > row["fresh_diff_se"])
            if test is not None:
                row["best_test"], row["best_test_std"] = stats(test["test_f1"])
                gates = join(root, name, SETUP, "gates")
                files = [join(gates, f"test_test_{i}.csv") for i, _ in chunks(cfg["test"])]
                g = [pd.read_csv(p) for p in files if exists(p)]
                if g:
                    g = pd.concat(g).drop_duplicates(["seed", "layer"], keep="last")
                    row["test_gates_by_layer"] = " ".join(f"{v:.3f}" for v in g.groupby("layer")["gate"].mean())
        final_rows.append(row)
    os.makedirs(root, exist_ok=True)
    for data, file in ((trial_rows, "trials.csv"), (final_rows, "final.csv")):
        if data:
            pd.DataFrame(data).to_csv(join(root, file), index=False)
    if final_rows:
        cols = ["dataset", "trials", "mode", "base_cv", "best_cv", "base_fresh", "best_fresh", "fresh_diff",
                "fresh_diff_se", "adopt", "base_test", "best_test", "test_gates_by_layer"]
        print(pd.DataFrame(final_rows).reindex(columns=cols).to_string(index=False), flush=True)


def end_time(root, hours):
    path = join(root, "deadline.json")
    if not exists(path):
        os.makedirs(root, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"end": time.time() + 3600 * hours}, f)
    with open(path) as f:
        return json.load(f)["end"]


def main():
    parser = argparse.ArgumentParser(description="The gated clique on our current configurations, in a time budget.")
    parser.add_argument("--hours", type=float, default=22, help="Time budget, from the first launch")
    parser.add_argument("--reserve", type=float, default=4, help="The last hours, kept for step 3")
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=cv.EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="cut_ratio, 2 trials of 2 runs, results/clique_search_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild the summaries")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        run_child(args.child, args.data_root, args.epochs)
        return
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        root, names, epochs = RESULTS + "_smoke", SMOKE["datasets"], min(args.epochs, SMOKE["epochs"])
        cfg = {"cap": SMOKE["cap"], "cv": SMOKE["cv"], "fresh": SMOKE["fresh"], "test": SMOKE["test"]}
    else:
        root, names, epochs = RESULTS, DATASETS, args.epochs
        cfg = {"cap": CAP, "cv": CV_RUNS, "fresh": FRESH_RUNS, "test": TEST_SEEDS}
    studies = load_studies(root, names)
    if not args.collect:
        end = end_time(root, 1.0 if args.smoke else args.hours)
        print(f"Ends {time.strftime('%m-%d %H:%M', time.localtime(end))}; no new trial after "
              f"{time.strftime('%m-%d %H:%M', time.localtime(end - 3600 * args.reserve * (not args.smoke)))}",
              flush=True)
        runner = Runner(args)
        search_and_bases(runner, root, names, cfg, studies, end - 3600 * args.reserve * (not args.smoke), epochs)
        runner.loop(lambda js=final_jobs(root, names, cfg, studies): js.pop(0) if js else None,
                    lambda *a: None, epochs)
    collect(root, names, cfg, studies)
    if args.smoke:
        final = pd.read_csv(join(root, "final.csv"))
        ok = runner.failed == 0 and final["best_test"].notna().all() and final["base_test"].notna().all()
        print("SMOKE PASSED" if ok else f"SMOKE FAILED ({runner.failed} jobs failed)", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
