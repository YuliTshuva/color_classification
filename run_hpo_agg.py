"""
Yuli Tshuva.
run_hpo_agg.py - run_hpo_cv's search with new aggregations instead of mean / sum / gcn
(copies_factored.py): gin, sage, sgc, pna (mean + std), sender_attn (GAT without the
receiver's term), and gat itself on the datasets whose copies graph can be built (GAT_FITS),
on the same 5 datasets.

Everything else is run_hpo_cv's: the coloring (I_O), the folds and training seeds (10 CV runs a
trial), pruning, and the ranges (its space.json, so the CV scores compare run by run). Added to
the space: the attention's heads and dropout (they only matter for sender_attn).

Start: run_hpo_cv's START_K best trials, each with every new aggregation.

Choice: per dataset the best CV trial over the aggregations; its 10 seeds on GLASS's
split give the test score. "adopt" = its CV beats the CV of run_hpo_cv's choice. The test set
is never used for selection. best_by_agg.csv lists every aggregation's best CV (no test).

Needs results/hpo_cv/ (trials.csv, final.csv, <dataset>/colors/space.json and jobs/).

Usage (server, in cc/ with the venv active):
  python run_hpo_agg.py --dataset cut_ratio --smoke --max-parallel 4   # results/hpo_agg_smoke/
  CUDA_VISIBLE_DEVICES=0,1,2,3 python run_hpo_agg.py --max-parallel 4  # rerun the same to resume
  python run_hpo_agg.py --collect

Results: results/hpo_agg/, laid out as results/hpo_cv/, plus best_by_agg.csv.
"""

# Imports
import run_hpo_cv as cv
import copies_factored as cf
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, json_to_distribution
from os.path import join
import json
import optuna
import os
import pandas as pd

SOURCE = join("results", "hpo_cv")
GAT = "gat"
AGGS = [cf.GIN, cf.SAGE, cf.SGC, cf.PNA, cf.SENDER_ATTN, GAT]
GAT_FITS = ("ppi_bp", "coreness", "cut_ratio")  # run_edge_colors built these graphs, not the others' (35M-1.3B edges)
ATTN_KEYS = ("attn_heads", "attn_dropout")
START_K = 2

rh.__file__ = os.path.abspath(__file__)  # the trial children run this script, with the patches
cv.RESULTS = cv.ROOT = rh.RESULTS = join("results", "hpo_agg")
cv.TRIALS = {"hpo_neuro": 25, "em_user": 60}  # the start configs included
cv.DEFAULT_TRIALS = 100
cv.SMOKE = {**cv.SMOKE, "trials": 7, "starts": 6}  # cut_ratio: 1 start per aggregation + 1 sampled trial

_trial_hps = cv.trial_hps


def aggs(name):
    return [a for a in AGGS if a != GAT or name in GAT_FITS]


def trial_hps(name, setup, p):
    q = {k: v for k, v in p.items() if k not in ATTN_KEYS}
    if p["aggregation"] == GAT:  # RGAT: 4 heads, its own edge list; residual and the attention keys do not apply
        hps = _trial_hps(name, setup, {**q, "aggregation": "attention", "residual": False})
        hps["explicit_edges"] = True
        return hps
    hps = _trial_hps(name, setup, q)
    if p["aggregation"] == cf.SENDER_ATTN:
        hps.update({k: p[k] for k in ATTN_KEYS})
    return hps


def build_starts(name):
    """run_hpo_cv's START_K best trials with every new aggregation, in run_hpo_cv's starts format."""
    t = pd.read_csv(join(SOURCE, "trials.csv"))
    t = t[(t["dataset"] == name) & (t["state"] == "COMPLETE")].sort_values(["cv_mean", "trial"], ascending=[False, True])
    starts = []
    for number in t["trial"].astype(int).head(START_K):
        with open(join(SOURCE, name, "colors", "jobs", f"{number}_trial.json")) as f:
            base = cv.params_of(name, json.load(f)["hps"])
        if base is None:
            print(f"[{name}] trial {number} is outside the space - left out", flush=True)
            continue
        for agg in aggs(name):
            p = {**base, "aggregation": agg, "attn_heads": 1, "attn_dropout": 0.0}
            starts.append({"id": f"{agg}_{number}", "params": p, "key": cv.hps_key(trial_hps(name, cv.SETUP, p)),
                           "cv_csv": None, "csvs": []})
    return starts


def build_space(name, starts):
    with open(join(SOURCE, name, "colors", "space.json")) as f:
        d = {k: json_to_distribution(v) for k, v in json.load(f).items()}
    d["aggregation"] = Cat(aggs(name))
    d["attn_heads"] = Cat([1, 2, 4])
    d["attn_dropout"] = FloatDistribution(0.0, 0.5, step=0.1)
    return d


def collect(root, cfg, names=cv.ORDER):
    base = pd.read_csv(join(SOURCE, "final.csv")).set_index("dataset")
    trial_rows, agg_rows, final_rows = [], [], []
    for n in names:
        if not os.path.exists(join(rh.study_dir(root, n, cv.SETUP), "study.log")):
            continue
        study = rh.load_study(root, n, cv.SETUP, cfg["trials"](n))
        for t in study.get_trials(deepcopy=False):
            trial_rows.append({"dataset": n, "trial": t.number, "start": t.user_attrs.get("start"),
                               "state": t.state.name,
                               "cv_mean": None if t.value is None else round(100 * t.value, 2), **t.params})
        done = [t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
                if not t.user_attrs.get("oom")]
        for agg in aggs(name):
            mine = [t for t in done if t.params["aggregation"] == agg]
            best = min(mine, key=lambda t: (-t.value, t.number)) if mine else None
            agg_rows.append({"dataset": n, "aggregation": agg, "complete": len(mine),
                             "trial": None if best is None else best.number,
                             "cv_mean": None if best is None else round(100 * best.value, 2),
                             "base_cv_mean": base.loc[n, "cv_mean"]})
        best = cv.best_trial(study)
        if best is None:
            continue
        row = {"dataset": n, "trial": best.number, "aggregation": best.params["aggregation"],
               "cv_mean": round(100 * best.value, 2), "base_cv_mean": base.loc[n, "cv_mean"],
               "adopt": round(100 * best.value, 2) > base.loc[n, "cv_mean"], "base_test": base.loc[n, "test_mean"]}
        df, _ = cv.final_seeds(root, n, best, cfg["final_seeds"])
        if df is not None:
            row.update({"test_mean": round(100 * df["test_f1"].mean(), 2),
                        "test_std": round(100 * df["test_f1"].std(), 2)})
        final_rows.append(row)
    for rows, file in ((trial_rows, "trials.csv"), (agg_rows, "best_by_agg.csv"), (final_rows, "final.csv")):
        if rows:
            pd.DataFrame(rows).to_csv(join(root, file), index=False)
    for rows in (agg_rows, final_rows):
        if rows:
            print(pd.DataFrame(rows).to_string(index=False), flush=True)


cv.build_starts, cv.build_space, cv.collect = build_starts, build_space, collect
rh.trial_hps = trial_hps

if __name__ == "__main__":
    cv.main()
