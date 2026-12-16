"""
Yuli Tshuva.
run_hpo_types.py - one more search for better results, where the GNN layer type is one of the
searched choices (ours, GAT, GIN, SAGE, SGC), scored on GLASS's own validation set. Fills a time
budget (default 34 hours).

Why GLASS's validation and not our cross-validation: on hpo_metab and hpo_neuro our CV folds score
~20 points above GLASS's validation and test, and model changes chosen by CV failed on test there
(reports/15_gnn_types.pdf).

Per dataset, one Optuna study (TPE, multivariate, grouped):
  type    ours / gat / gin / sage / sgc (run_gnn_types' definitions; GAT is real only on ppi_bp,
          coreness and cut_ratio, sender attention elsewhere)
  then    run_gnn_types.space_of(dataset, type): the same wide space as run_gnn_types
Starts (results/hpo_types/starts.json, built on the laptop): the paper's config, the current
(CV-chosen) config, and run_gnn_types' best trial of each type. They are the first trials.

Steps
  1. Search: a trial is seeds 0-2 on GLASS's split, scored by mean validation micro-F1. Median
     pruning on seed 0 after 10 trials (run_hpo's). Datasets share the GPU time by SHARES.
  2. Final (the last --reserve hours): per dataset, the TOP trials by that score, plus the paper's
     config and the current config, run seeds 3-9. The winner is the top trial with the best mean
     validation over seeds 3-9 (seeds no choice has used). "adopt" when its mean paired validation
     difference to the paper's config on seeds 3-9 is above twice the difference's standard error.
     Test is reported (seeds 0-9) and never used to choose.

Usage (server, in the project folder with the venv active):
  python run_hpo_types.py --smoke --max-parallel 3                   # cut_ratio, results/hpo_types_smoke/
  CUDA_VISIBLE_DEVICES=0,1,2 python run_hpo_types.py --hours 34 --max-parallel 3
  python run_hpo_types.py --collect
The first launch fixes the end time (deadline.json); rerun the same command to resume.

Results (results/hpo_types/): <dataset>/search/{study.log, trials/<n>.csv, jobs/, logs/},
trials.csv (every trial), final.csv (per dataset: paper, current and winner, validation and test).
"""

# Imports
import run_gnn_types as gt  # its imports apply the factored copies patches and the new layer types
import run_hpo_cv as cv
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, IntDistribution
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

RESULTS = join("results", "hpo_types")
SETUP = "search"
DATASETS = ["hpo_neuro", "em_user", "hpo_metab", "cut_ratio", "ppi_bp", "coreness"]  # slowest first
SHARES = {"hpo_neuro": 28, "em_user": 24, "hpo_metab": 20, "cut_ratio": 10, "ppi_bp": 10, "coreness": 8}
CAP = 400  # most trials per dataset
TOP = 5  # finalists per dataset
MAX_TYPE_FAILS = 3  # a type with this many crashed trials on a dataset is no longer run there
SEARCH_SEEDS, FINAL_SEEDS = [0, 1, 2], [3, 4, 5, 6, 7, 8, 9]
SMOKE = {"datasets": ["cut_ratio"], "cap": 9, "search": [0], "final": [1], "top": 2, "epochs": 15}
DONE_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

def starts_of(name):
    with open(join(RESULTS, "starts.json")) as f:
        return json.load(f)[name]


def suggest(trial, key, dist):
    if isinstance(dist, Cat):
        return trial.suggest_categorical(key, dist.choices)
    if isinstance(dist, FloatDistribution):
        return trial.suggest_float(key, dist.low, dist.high, step=dist.step, log=dist.log)
    if isinstance(dist, IntDistribution):
        return trial.suggest_int(key, dist.low, dist.high, step=dist.step, log=dist.log)
    raise TypeError(dist)


def ask(study, name, banned):
    """A new trial: an enqueued start or a sampled one. Fixed starts (paper, current) carry their hps
    and no params. Returns (trial, kind, hps); kind None for a fixed start."""
    trial = study.ask()
    fixed = trial.user_attrs.get("fixed_index")
    if fixed is not None:
        return trial, None, starts_of(name)[fixed]["hps"]
    kind = trial.suggest_categorical("type", gt.TYPES)
    params = {k: suggest(trial, k, d) for k, d in gt.space_of(name, kind).items()}
    return trial, kind, gt.trial_hps(name, kind, params)


def load_studies(root, names):
    out = {}
    for name in names:
        d = join(root, name, SETUP)
        os.makedirs(join(d, "trials"), exist_ok=True)
        sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, group=True, constant_liar=True,
                                             n_startup_trials=10)
        study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"{name}_{SETUP}",
                                    storage=rh.make_storage(join(d, "study.log")), load_if_exists=True)
        if not study.get_trials(deepcopy=False):
            for i, s in enumerate(starts_of(name)):
                if s.get("type"):
                    study.enqueue_trial({"type": s["type"], **s["params"]}, user_attrs={"start": s["label"]})
                else:  # fixed hps, no params
                    study.enqueue_trial({}, user_attrs={"start": s["label"], "fixed_index": i})
        out[name] = study
    return out


def kind_of(t):
    return t.params.get("type")


def fails_by_type(study):
    out = {}
    for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.FAIL]):
        out[kind_of(t)] = out.get(kind_of(t), 0) + 1
    return out


def ranked(study):
    """Complete, not out-of-memory trials, best score first."""
    done = [t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
            if not t.user_attrs.get("oom")]
    return sorted(done, key=lambda t: (-t.value, t.number))


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class Runner:
    """Runs jobs on the GPU slots, one per slot (each job is one child process)."""

    def __init__(self, args):
        self.args, self.running, self.failed = args, {}, 0
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
            else [str(g) for g in range(torch.cuda.device_count())]
        self.slots = gpus[:args.max_parallel] or [None]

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
        cmd = [sys.executable, os.path.abspath(__file__), "--child", path, "--data-root", self.args.data_root,
               "--epochs", str(epochs)]
        self.running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, jb,
                              time.time())
        print(f"  {time.strftime('%m-%d %H:%M')} {jb['step']} {jb['dataset']} {jb['number']} ({jb['label']}) "
              f"on GPU {self.slots[slot]}", flush=True)

    def loop(self, next_job, on_done, epochs):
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


def trial_job(root, name, t, seeds, step, prune=None):
    return {"step": step, "dataset": name, "number": t.number, "hps": t.user_attrs["hps"], "seeds": seeds,
            "csv": rh.trial_csv(root, name, SETUP, t.number), "prune_below": prune, "dir": join(root, name, SETUP),
            "label": t.user_attrs.get("start") or kind_of(t), "trial": t}


def search(runner, root, names, cfg, studies, search_end, epochs):
    used = {n: 0.0 for n in names}
    for n in names:
        for t in studies[n].get_trials(deepcopy=False):
            df = gt.read_csv(rh.trial_csv(root, n, SETUP, t.number))
            used[n] += 0.0 if df is None else float(df["seconds"].sum())
    orphans = [(n, t) for n, st in studies.items()
               for t in st.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING])]

    def next_job():
        while time.time() < search_end:
            if orphans:
                n, t = orphans.pop(0)
                return trial_job(root, n, t, cfg["search"], "trials")
            todo = [n for n in names if gt.started(studies[n]) < cfg["cap"]]
            if not todo:
                return None
            busy = {n: sum(time.time() - s for _, _, j, s in runner.running.values() if j["dataset"] == n) for n in names}
            n = min(todo, key=lambda n: (used[n] + busy[n]) / SHARES.get(n, 1))
            banned = {k for k, c in fails_by_type(studies[n]).items() if c >= MAX_TYPE_FAILS}
            trial, kind, hps = ask(studies[n], n, banned)
            if kind in banned:  # this type keeps crashing here: not run, counted as pruned
                studies[n].tell(trial.number, state=optuna.trial.TrialState.PRUNED)
                continue
            trial.set_user_attr("hps", hps)
            frozen = studies[n].get_trials(deepcopy=False)[trial.number]
            return trial_job(root, n, frozen, cfg["search"], "trials", rh.prune_threshold(studies[n]))
        return None

    def on_done(jb, crashed, seconds):
        n = jb["dataset"]
        outcome = rh.finish_trial(studies[n], root, n, SETUP, jb["trial"], len(cfg["search"]), crashed)
        used[n] += seconds
        print(f"  done {n} trial {jb['number']} ({jb['label']}): {outcome}", flush=True)

    runner.loop(next_job, on_done, epochs)


def finalists(study, top):
    """The TOP trials by search score, plus the paper's and the current config."""
    picks = ranked(study)[:top]
    for t in study.get_trials(deepcopy=False):
        if t.user_attrs.get("start") in ("paper", "current") and t.number not in [p.number for p in picks]:
            picks.append(t)
    return picks


def final_jobs(root, names, cfg, studies):
    out = []
    for n in names:
        for t in finalists(studies[n], cfg["top"]):
            df = gt.read_csv(rh.trial_csv(root, n, SETUP, t.number))
            if df is None or not set(cfg["final"]) <= set(df["seed"]):
                out.append(trial_job(root, n, t, cfg["search"] + cfg["final"], "final"))
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def seeds_of(root, name, t, seeds):
    df = gt.read_csv(rh.trial_csv(root, name, SETUP, t.number))
    if df is None:
        return None
    df = df[df["seed"].isin(seeds) & (df["val_f1"] >= 0)].set_index("seed").sort_index()
    return df if set(seeds) <= set(df.index) else None


def collect(root, names, cfg, studies):
    trial_rows, final_rows = [], []
    for n in names:
        st = studies[n]
        for t in st.get_trials(deepcopy=False):
            trial_rows.append({"dataset": n, "trial": t.number, "state": t.state.name, "start": t.user_attrs.get("start"),
                               "oom": t.user_attrs.get("oom"),
                               "score": None if t.value is None else round(100 * t.value, 2), **t.params})
        every = cfg["search"] + cfg["final"]
        res = {}
        for t in finalists(st, cfg["top"]):
            df = seeds_of(root, n, t, every)
            if df is not None:
                res[t.number] = (t, df)
        tops = [res[t.number] for t in ranked(st)[:cfg["top"]] if t.number in res]
        paper = next((v for v in res.values() if v[0].user_attrs.get("start") == "paper"), None)
        current = next((v for v in res.values() if v[0].user_attrs.get("start") == "current"), None)
        row = {"dataset": n, "trials": len([t for t in st.get_trials(deepcopy=False) if t.state in DONE_STATES])}
        for label, v in (("paper", paper), ("current", current)):
            if v is not None:
                row[f"{label}_val"] = round(100 * v[1].loc[cfg["final"], "val_f1"].mean(), 2)
                row[f"{label}_test"] = round(100 * v[1]["test_f1"].mean(), 2)
                row[f"{label}_test_std"] = round(100 * v[1]["test_f1"].std(), 2)
        if tops:
            t, df = max(tops, key=lambda v: v[1].loc[cfg["final"], "val_f1"].mean())
            row.update({"winner": t.number, "winner_start": t.user_attrs.get("start"), "winner_type": kind_of(t),
                        "winner_score": round(100 * t.value, 2),
                        "winner_val": round(100 * df.loc[cfg["final"], "val_f1"].mean(), 2),
                        "winner_test": round(100 * df["test_f1"].mean(), 2),
                        "winner_test_std": round(100 * df["test_f1"].std(), 2)})
            if paper is not None:
                diff = 100 * (df.loc[cfg["final"], "val_f1"] - paper[1].loc[cfg["final"], "val_f1"])
                se = diff.std() / len(diff) ** 0.5 if len(diff) > 1 else float("nan")
                row.update({"val_diff": round(diff.mean(), 2), "val_diff_se": round(se, 2),
                            "adopt": bool(diff.mean() > 2 * se) if se == se else None})
            row["winner_hps"] = json.dumps(t.user_attrs["hps"])
        final_rows.append(row)
    os.makedirs(root, exist_ok=True)
    for data, file in ((trial_rows, "trials.csv"), (final_rows, "final.csv")):
        if data:
            pd.DataFrame(data).to_csv(join(root, file), index=False)
    if final_rows:
        cols = ["dataset", "trials", "winner_type", "winner_start", "paper_val", "winner_val", "val_diff",
                "val_diff_se", "adopt", "paper_test", "current_test", "winner_test"]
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
    parser = argparse.ArgumentParser(description="Search over the GNN layer types too, scored on GLASS's validation.")
    parser.add_argument("--hours", type=float, default=34, help="Time budget, from the first launch")
    parser.add_argument("--reserve", type=float, default=6, help="The last hours, kept for the final seeds")
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=cv.EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="cut_ratio, 9 trials of 1 seed, results/hpo_types_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild the summaries")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        rh.run_trial(args.child, args.data_root, args.epochs)  # GLASS's split (run_hpo's glass_split)
        return
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        root, names, epochs = RESULTS + "_smoke", SMOKE["datasets"], min(args.epochs, SMOKE["epochs"])
        cfg = {"cap": SMOKE["cap"], "search": SMOKE["search"], "final": SMOKE["final"], "top": SMOKE["top"]}
        reserve = 0.0
    else:
        root, names, epochs = RESULTS, DATASETS, args.epochs
        cfg = {"cap": CAP, "search": SEARCH_SEEDS, "final": FINAL_SEEDS, "top": TOP}
        reserve = args.reserve
    studies = load_studies(root, names)
    runner = Runner(args)
    if not args.collect:
        end = end_time(root, 2.0 if args.smoke else args.hours)
        search_end = end - 3600 * reserve
        print(f"Ends {time.strftime('%m-%d %H:%M', time.localtime(end))}; no new trial after "
              f"{time.strftime('%m-%d %H:%M', time.localtime(search_end))}", flush=True)
        search(runner, root, names, cfg, studies, search_end, epochs)
        jobs = final_jobs(root, names, cfg, studies)
        runner.loop(lambda: jobs.pop(0) if jobs else None, lambda *a: None, epochs)
    collect(root, names, cfg, studies)
    if args.smoke and not args.collect:
        final = pd.read_csv(join(root, "final.csv"))
        ok = runner.failed == 0 and final["winner_test"].notna().all() and final["paper_test"].notna().all()
        print("SMOKE PASSED" if ok else f"SMOKE FAILED ({runner.failed} jobs failed)", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
