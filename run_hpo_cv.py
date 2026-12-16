"""
Yuli Tshuva.
run_hpo_cv.py - the last search before the paper, on the 5 datasets where we are behind
(hpo_neuro, em_user, ppi_bp, coreness, cut_ratio). Each trial is scored by cross-validation
instead of the single validation split, and the search starts from what we already have.

Why CV: in run_hpo_deep the validation split picked deep models that lost ~3.5 test points
on hpo_neuro and em_user; run_cv_select's 5-fold CV picks never fell like that.

Score: GLASS's train + val pooled and dealt into 5 folds (run_cv_select.cv_split), twice,
with two fold assignments = 10 runs. Run k is repeat k // 5, fold k % 5, training seed k,
so repeat 0 is exactly run_cv_select's folds. A trial's value is its mean validation
micro-F1 over the 10 runs. Median pruning on run 0 (run_hpo's).

Start: run_cv_select's candidates (the paper's config, the old search's 10 best trials,
em_user's 16 grid points) are the first trials; their 5 folds are copied, only repeat 1
is trained. Then run_hpo_deep's 3 best trials per dataset (all 10 runs).

Space: run_hpo's parameters (coloring I_O; GLASS's start vector on the synthetic ones; no
attention, not exact on the factored copies) plus layers 1-6 and a residual switch.
em_user also picks the training recipe (glass / full, as in run_em_user_grid). Ranges come
from the old search's RANGE_TOP best trials and the start configs: numbers from their min
to their max, widened a step; categories as seen. Fixed on the first run (space.json).

Choice: per dataset the best CV trial; its 10 seeds on GLASS's split give the test score
(reused when it already has them). It replaces the paper's config only if its CV beats
the paper's config's CV (final.csv, "adopt"). The test set is never used for selection.

Usage (server, in cc/ with the venv active):
  python run_hpo_cv.py --dataset cut_ratio --smoke --max-parallel 4   # results/hpo_cv_smoke/
  CUDA_VISIBLE_DEVICES=0,1,2,3 python run_hpo_cv.py --max-parallel 4  # rerun the same to resume
  python run_hpo_cv.py --collect

Results (results/hpo_cv/):
  <dataset>/colors/space.json, starts.json  <- the search space, the start configs
  <dataset>/colors/trials/<n>.csv           <- one row per CV run of trial n
  <dataset>/colors/final/<n>.csv            <- the chosen trial's 10 seeds (when not already run)
  trials.csv                                <- every trial: params, state, CV mean
  final.csv                                 <- per dataset: chosen trial, CV vs the paper's, test
"""

# Imports
import run_hpo_copies  # the factored copies patches; its trial_hps takes the coloring as a param
import run_hpo as rh
import run_cv_select as cvs
from run_em_user_grid import FULL_BASE
from run_gpen_compare import GLASS_CONFIGS, REAL
from train08 import EPOCHS
import optuna
from optuna.distributions import (CategoricalDistribution as Cat, FloatDistribution, IntDistribution,
                                  distribution_to_json, json_to_distribution)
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

RESULTS = join("results", "hpo_cv")
ORDER = ["hpo_neuro", "em_user", "ppi_bp", "coreness", "cut_ratio"]  # slowest first
SETUP = "colors"
TRIALS = {"hpo_neuro": 25, "em_user": 80}  # the start configs included
DEFAULT_TRIALS = 100
N_FOLDS, REPEATS, FINAL_SEEDS = 5, 2, 10
RANGE_TOP, DEEP_K = 20, 3
# Smoke: 2 start configs + 1 sampled trial, runs 0-5 (so repeat 1 is trained too), 15 epochs
SMOKE = {"trials": 3, "starts": 2, "runs": 6, "final_seeds": 2, "epochs": 15}

rh.__file__ = os.path.abspath(__file__)  # the trial children run this script, with the patches
rh.RESULTS = RESULTS
rh.ORDER = ORDER
rh.SETUPS = {SETUP: {"real": "I_O", "synthetic": "I_O"}, "colors_fair": {"synthetic": "I_O"}}
ROOT = RESULTS  # set by main (smoke or not)


# ---------------------------------------------------------------------------
# Parameters <-> hps
# ---------------------------------------------------------------------------

def full_trial_hps(p):
    """em_user with run_em_user_grid's full-batch recipe; batch and input dropout do not apply."""
    hps = copy.deepcopy(FULL_BASE)
    hidden, layers = p["hidden"], p["layers"]
    width = hidden * layers if p["jk"] else hidden
    hps.update({"graph_agg": p["aggregation"], "readout": p["pooling"], "gnn_embedding_dim": hidden,
                "gnn_hidden_dim": hidden, "k_gnn_layers": layers, "jk": p["jk"],
                "pma_heads": next(h for h in (4, 2, 1) if width % h == 0), "lr": p["lr"],
                "gnn_dropout_rate": p["dropout"], "weight_decay": p["weight_decay"],
                "norm": None if p["norm"] == "none" else p["norm"], "color_mlp_hidden_dims": p["head"]})
    return hps


def trial_hps(name, setup, p):
    """The hps of a trial: run_hpo's (real: I_O with copies; synthetic: colors_fair), or em_user's
    full recipe, with the residual switch on top."""
    q = {k: v for k, v in p.items() if k not in ("residual", "recipe")}
    if p.get("recipe") == "full":
        hps = full_trial_hps(q)
    elif name in REAL:
        hps = run_hpo_copies.trial_hps(name, SETUP, {**q, "coloring": "I_O"})
    else:
        hps = run_hpo_copies._trial_hps(name, "colors_fair", q)  # run_hpo's own
    if p.get("residual"):
        hps["residual"] = True
    return hps


def _rounded(v):
    if isinstance(v, float):
        return float(f"{v:.10g}")
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    return v


def hps_key(hps):
    """Equal for the same model (residual off = no residual key)."""
    h = {k: v for k, v in hps.items() if not (k == "residual" and not v)}
    return json.dumps(_rounded(h), sort_keys=True, default=str)


def params_of(name, hps):
    """The search parameters that give exactly these hps, or None."""
    full = not hps.get("glass_stop", False)
    if (full and name != "em_user") or hps.get("backbone") != "rgcn":
        return None
    batch = 1.0 if full else next((b for b in (0.5, 1.0, 2.0)
                                   if max(1, round(GLASS_CONFIGS[name]["batch_size"] * b)) == hps["batch_size"]), None)
    if batch is None:
        return None
    p = {"aggregation": hps["graph_agg"], "pooling": hps["readout"], "hidden": int(hps["gnn_hidden_dim"]),
         "layers": int(hps["k_gnn_layers"]), "lr": float(hps["lr"]), "dropout": float(hps["gnn_dropout_rate"]),
         "input_dropout": float(hps.get("input_dropout", 0.0)), "batch": batch,
         "weight_decay": float(hps["weight_decay"]), "norm": "none" if hps["norm"] is None else hps["norm"],
         "jk": bool(hps["jk"]), "head": int(hps["color_mlp_hidden_dims"]),
         "residual": bool(hps.get("residual", False))}
    if name == "em_user":
        p["recipe"] = "full" if full else "glass"
    return p if hps_key(trial_hps(name, SETUP, p)) == hps_key(hps) else None


# ---------------------------------------------------------------------------
# Start configs and space (built once per dataset, then read from the study dir)
# ---------------------------------------------------------------------------

def old_top(name):
    """Params of the old search's RANGE_TOP best complete trials (attention left out)."""
    if name in REAL:
        t = pd.read_csv(join("results", "hpo_copies", "trials.csv"), float_precision="round_trip")
        t = t[(t["dataset"] == name) & (t["state"] == "COMPLETE")]
    else:
        t = pd.read_csv(join("results", "hpo", "trials.csv"), float_precision="round_trip")
        t = t[(t["dataset"] == name) & (t["setup"] == "colors_fair") & (t["state"] == "COMPLETE")]
    t = t[t["aggregation"] != "attention"].sort_values("value", ascending=False).head(RANGE_TOP)
    return [{k: cvs.TYPES.get(k, str)(r[k]) for k in cvs.PARAMS} for _, r in t.iterrows()]


def build_starts(name):
    """[{id, params, key, cv_csv, csvs}]: run_cv_select's candidates (with their 5 folds), then
    run_hpo_deep's DEEP_K best; identical models once."""
    found = []
    path = join("results", "cv_select", name, "candidates.json")
    with open(path) as f:
        for cid, c in json.load(f).items():
            cv = join("results", "cv_select", name, "cv", f"{cid}.csv")
            found.append((cid, c["hps"], cv if os.path.exists(cv) else None, c["csvs"]))
    found += [(cid, hps, None, csvs) for cid, hps, _, csvs in cvs.deep_candidates(name)][:DEEP_K]
    starts, seen = [], set()
    for cid, hps, cv, csvs in found:
        p = params_of(name, hps)
        if p is None:
            print(f"[{name}] start config {cid} is outside the space - left out", flush=True)
            continue
        key = hps_key(hps)
        if key not in seen:
            seen.add(key)
            starts.append({"id": cid, "params": p, "key": key, "cv_csv": cv, "csvs": csvs})
    return starts


def build_space(name, starts):
    rows = old_top(name) + [s["params"] for s in starts]
    d = {}
    for k in ("aggregation", "pooling", "hidden", "batch", "weight_decay", "norm", "jk", "head"):
        d[k] = Cat(sorted({r[k] for r in rows}))
    lrs = [r["lr"] for r in rows]
    d["lr"] = FloatDistribution(max(1e-4, min(lrs) / 2), min(1e-2, max(lrs) * 2), log=True)
    for k in ("dropout", "input_dropout"):
        vals = [r[k] for r in rows]
        d[k] = FloatDistribution(max(0.0, round(min(vals) - 0.1, 1)), min(0.6, round(max(vals) + 0.1, 1)), step=0.1)
    d["layers"] = IntDistribution(1, 6)
    d["residual"] = Cat([False, True])
    if name == "em_user":
        d["recipe"] = Cat(["glass", "full"])
    return d


_cache = {}


def setup_files(name):
    """(space, starts) of the dataset: built and saved on the first run, read after."""
    if name in _cache:
        return _cache[name]
    d = rh.study_dir(ROOT, name, SETUP)
    sp, st = join(d, "space.json"), join(d, "starts.json")
    if not (os.path.exists(sp) and os.path.exists(st)):
        os.makedirs(d, exist_ok=True)
        starts = build_starts(name)
        space_ = build_space(name, starts)
        with open(st, "w") as f:
            json.dump(starts, f, indent=1)
        with open(sp, "w") as f:
            json.dump({k: distribution_to_json(v) for k, v in space_.items()}, f, indent=1)
    with open(sp) as f:
        space_ = {k: json_to_distribution(v) for k, v in json.load(f).items()}
    with open(st) as f:
        starts = json.load(f)
    _cache[name] = (space_, starts)
    return _cache[name]


def space(name, setup=SETUP):
    return dict(setup_files(name)[0])


_load_study = rh.load_study


def load_study(root, name, setup, n_trials):
    """run_hpo's study; a new one gets the start configs as its first trials."""
    study = _load_study(root, name, setup, n_trials)
    if not study.get_trials(deepcopy=False):
        starts = setup_files(name)[1]
        for s in starts[:SMOKE["starts"]] if root.endswith("_smoke") else starts:
            study.enqueue_trial(s["params"], user_attrs={"start": s["id"]})
    return study


rh.space = space
rh.trial_hps = trial_hps
rh.load_study = load_study
rh.finalists = lambda study, k: []  # no validation finalists: the CV choice runs its seeds in run_finals
rh.collect = lambda root, cfg: None  # this script's collect runs after the finals


# ---------------------------------------------------------------------------
# One trial's CV runs (child process): run_hpo's run_trial with the folds as its "seeds"
# ---------------------------------------------------------------------------

def fold_split(prep, name, k):
    cvs.FOLD_SEED = k // N_FOLDS
    return cvs.cv_split(prep, name, k % N_FOLDS, N_FOLDS)


def copy_start_folds(job):
    """A start config's 5 folds from run_cv_select (repeat 0, the same folds and seeds)."""
    if os.path.exists(job["csv"]):
        return
    with open(join(os.path.dirname(os.path.dirname(job["csv"])), "starts.json")) as f:
        starts = json.load(f)
    key = hps_key(job["hps"])
    for s in starts:
        if s["key"] == key and s["cv_csv"] and os.path.exists(s["cv_csv"]):
            df = pd.read_csv(s["cv_csv"], on_bad_lines="skip").dropna(subset=["seed", "val_f1"])
            df = df[df["seed"].astype(int) < N_FOLDS].drop_duplicates("seed", keep="last")
            if len(df):
                df.to_csv(job["csv"], index=False)
                print(f"[{job['dataset']}] trial {job['number']}: folds {sorted(df['seed'].astype(int))} "
                      f"copied from {s['cv_csv']}", flush=True)
            return


def run_cv_trial(job_path, data_root, epochs):
    with open(job_path) as f:
        copy_start_folds(json.load(f))
    rh.glass_split = fold_split
    rh.run_trial(job_path, data_root, epochs)


# ---------------------------------------------------------------------------
# The choice and its 10 seeds
# ---------------------------------------------------------------------------

def best_trial(study):
    done = [t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
            if not t.user_attrs.get("oom")]
    return min(done, key=lambda t: (-t.value, t.number)) if done else None


def start_of(name, trial):
    sid = trial.user_attrs.get("start")
    return next((s for s in setup_files(name)[1] if s["id"] == sid), None) if sid else None


def final_csv(root, name, number):
    return join(rh.study_dir(root, name, SETUP), "final", f"{number}.csv")


def final_seeds(root, name, trial, n_seeds):
    """(seed rows, source) of the trial's 10 seeds on GLASS's split, or (None, None)."""
    s = start_of(name, trial)
    sources = ([(s["csvs"], "earlier run")] if s else []) + [([final_csv(root, name, trial.number)], "this run")]
    for paths, source in sources:
        df = cvs.seeds_of(paths)
        if df is not None and set(range(n_seeds)) <= set(df["seed"]):
            return df[df["seed"] < n_seeds], source
    return None, None


def gpu_slots(max_parallel):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
        else [str(g) for g in range(torch.cuda.device_count())]
    return gpus[:max_parallel] or [None]


def run_finals(args, root, cfg, names):
    """The best CV trial of each dataset on seeds 0-9 of GLASS's split, one child per dataset."""
    todo = []
    for n in names:
        study = rh.load_study(root, n, SETUP, cfg["trials"](n))
        t = best_trial(study)
        if t is None or final_seeds(root, n, t, cfg["final_seeds"])[0] is not None:
            continue
        path = final_csv(root, n, t.number)
        df = cvs.seeds_of([path])
        have = set() if df is None else set(df["seed"])
        seeds = [s for s in range(cfg["final_seeds"]) if s not in have]
        d = rh.study_dir(root, n, SETUP)
        for sub in ("final", "jobs", "logs"):
            os.makedirs(join(d, sub), exist_ok=True)
        job_path = join(d, "jobs", f"{t.number}_final.json")
        with open(job_path, "w") as f:
            json.dump({"dataset": n, "number": t.number, "hps": t.user_attrs["hps"], "seeds": seeds, "csv": path,
                       "prune_below": None}, f)
        todo.append((n, t.number, job_path))
    slots, running = gpu_slots(args.max_parallel), {}
    while todo or running:
        for slot in [i for i in range(len(slots)) if i not in running]:
            if not todo:
                break
            n, number, job_path = todo.pop(0)
            env = dict(os.environ)
            if slots[slot] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slots[slot]
            log = open(join(rh.study_dir(root, n, SETUP), "logs", f"{number}_final.log"), "a")
            cmd = [sys.executable, os.path.abspath(__file__), "--run-final", job_path, "--data-root",
                   args.data_root, "--epochs", str(cfg["epochs"])]
            running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, n, number)
            print(f"  final seeds of {n} trial {number} on GPU {slots[slot]}", flush=True)
        time.sleep(5)
        for slot, (proc, log, n, number) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            print(f"  {'FAILED' if proc.returncode else 'done'} final seeds of {n} trial {number}", flush=True)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def collect(root, cfg, names=ORDER):
    trial_rows, final_rows = [], []
    for n in names:
        if not os.path.exists(join(rh.study_dir(root, n, SETUP), "study.log")):
            continue
        study = rh.load_study(root, n, SETUP, cfg["trials"](n))
        for t in study.get_trials(deepcopy=False):
            df = rh.read_trial(root, n, SETUP, t.number)
            runs = None if df is None else df[df["seed"] < cfg["trial_seeds"]]
            trial_rows.append({"dataset": n, "trial": t.number, "start": t.user_attrs.get("start"),
                               "state": t.state.name,
                               "cv_mean": None if t.value is None else round(100 * t.value, 2),
                               "cv_std": None if runs is None or runs.empty else round(100 * runs["val_f1"].std(), 2),
                               "runs": 0 if runs is None else len(runs), **t.params})
        best = best_trial(study)
        if best is None:
            continue
        paper = next((t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
                      if t.user_attrs.get("start") == "paper"), None)
        paper_df = cvs.seeds_of(start_of(n, paper)["csvs"]) if paper else None
        row = {"dataset": n, "trial": best.number, "start": best.user_attrs.get("start"),
               "cv_mean": round(100 * best.value, 2),
               "paper_cv_mean": None if paper is None else round(100 * paper.value, 2),
               "adopt": paper is not None and best.value > paper.value,
               "paper_test": None if paper_df is None else round(100 * paper_df[paper_df["seed"] < 10]["test_f1"].mean(), 2),
               "layers": best.params.get("layers"), "residual": best.params.get("residual")}
        df, source = final_seeds(root, n, best, cfg["final_seeds"])
        if df is not None:
            row.update({"test_mean": round(100 * df["test_f1"].mean(), 2),
                        "test_std": round(100 * df["test_f1"].std(), 2), "seeds_from": source})
        final_rows.append(row)
    if trial_rows:
        pd.DataFrame(trial_rows).to_csv(join(root, "trials.csv"), index=False)
    if final_rows:
        final = pd.DataFrame(final_rows)
        final.to_csv(join(root, "final.csv"), index=False)
        print(final.to_string(index=False))


def main():
    global ROOT
    parser = argparse.ArgumentParser(description="The last search: CV-scored, from the configs we have.")
    parser.add_argument("--dataset", default="all", choices=ORDER + ["all"])
    parser.add_argument("--exclude", nargs="+", default=[], choices=ORDER)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="3 trials of 6 runs, 15 epochs, results/hpo_cv_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild trials.csv and final.csv")
    parser.add_argument("--run-trial", help=argparse.SUPPRESS)  # internal: one trial's CV runs
    parser.add_argument("--run-final", help=argparse.SUPPRESS)  # internal: the choice's seeds
    args = parser.parse_args()

    if args.run_trial:
        run_cv_trial(args.run_trial, args.data_root, args.epochs)
        return
    if args.run_final:
        rh.run_trial(args.run_final, args.data_root, args.epochs)  # GLASS's split, as run_hpo's finalists
        return
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ROOT = RESULTS + ("_smoke" if args.smoke else "")
    if args.smoke:
        cfg = {"trials": lambda n: SMOKE["trials"], "trial_seeds": SMOKE["runs"], "finalists": 0,
               "final_seeds": SMOKE["final_seeds"], "epochs": SMOKE["epochs"]}
    else:
        cfg = {"trials": lambda n: TRIALS.get(n, DEFAULT_TRIALS), "trial_seeds": N_FOLDS * REPEATS, "finalists": 0,
               "final_seeds": FINAL_SEEDS, "epochs": args.epochs}
    names = [n for n in ORDER if n not in args.exclude] if args.dataset == "all" else [args.dataset]
    if not args.collect:
        args.dataset, args.setups = "all", [SETUP]  # run_hpo's run_all reads these
        rh.ORDER = names
        rh.run_all(args, ROOT, cfg)
        run_finals(args, ROOT, cfg, names)
    collect(ROOT, cfg, names)


if __name__ == "__main__":
    main()
