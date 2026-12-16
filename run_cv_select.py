"""
Yuli Tshuva.
run_cv_select.py - pick each dataset's configuration by 5-fold cross-validation instead
of one validation split, with no new search: the candidates are configurations we
already have, all with the paper's coloring (I_O).

Candidates per dataset (CANDIDATES):
  paper    - the configuration in the paper's table
  search   - the TOP_K best trials of the existing search by their 3-seed validation
             (real: results/hpo_copies, coloring set to I_O as in run_coloring_check;
              synthetic: results/hpo colors_fair)
  grid     - em_user only: the 16 points of run_em_user_grid
  deep     - with --with-deep: the 3 best trials of results/hpo_deep
Identical configurations are kept once.

Cross-validation: train + validation of GLASS's split (seed 0's for the synthetic
datasets) are pooled and dealt into 5 folds (stratified when single-label). Fold k trains
on the other 4 and early-stops and is scored on fold k, with seed k. A candidate's CV
score is its mean fold score. The test set is never used for selection (its scores are
written per fold but not read).

Final: the best CV candidate on GLASS's split, seeds 0-9, test mean +- std, as in the
paper. A candidate that already has these 10 seeds (the paper's, the grid's, a search
finalist) is not rerun.

Usage (server, in cc/ with the venv active):
  python run_cv_select.py --smoke --max-parallel 4     # 2 candidates, 2 folds, 15 epochs, results/cv_select_smoke/
  python run_cv_select.py --max-parallel 4             # rerun the same to resume
  python run_cv_select.py --with-deep --max-parallel 4 # also the deep run's trials, once it is done
  python run_cv_select.py --collect

Results (results/cv_select/):
  <dataset>/candidates.json          <- id -> hps
  <dataset>/cv/<id>.csv              <- one row per fold
  <dataset>/final/<id>.csv           <- the chosen candidate's 10 seeds (when not already run)
  cv.csv                             <- every candidate: CV mean / std, its old validation score
  final.csv                          <- per dataset: the chosen candidate, test mean +- std, the paper's
"""

# Imports
import run_hpo_copies  # the factored copies patches; run_hpo's trial_hps with the coloring as a param
import run_hpo as rh
from run_gpen_compare import (REAL, load_dataset, prepare, glass_split, split_node_targets, build_copy_edges,
                              build_member_pairs, train, make_row, append_row, is_oom, free_memory)
from train08 import EPOCHS
from os.path import join
import argparse
import json
import os
import pandas as pd
import subprocess
import sys
import time
import torch

RESULTS = join("results", "cv_select")
ORDER = ["hpo_neuro", "hpo_metab", "em_user", "ppi_bp", "coreness", "density", "component", "cut_ratio"]
N_FOLDS, FINAL_SEEDS, TOP_K, DEEP_K = 5, 10, 10, 3
FOLD_SEED = 0  # the fold assignment
COLORING = "I_O"
SMOKE = {"candidates": 2, "folds": 2, "final_seeds": 2, "epochs": 15}

# The paper's configurations (as in run_hpo_deep)
PAPER = {"hpo_neuro": [join("results", "coloring_check", "hpo_neuro", "jobs", f"seeds_{s}.json")
                       for s in ("0-4", "5-9")],
         "hpo_metab": [join("results", "hpo_copies", "hpo_metab", "colors", "jobs", "142_final.json")],
         "em_user": [join("results", "em_user_grid", "jobs", "full__gcn__mean__h128.json")],
         "ppi_bp": [join("results", "coloring_check", "ppi_bp", "jobs", "seeds_0-9.json")],
         **{n: [join("results", "hpo", n, "colors_fair", "jobs", f"{t}_final.json")]
            for n, t in [("coreness", 299), ("density", 266), ("component", 0), ("cut_ratio", 134)]}}
PARAMS = ["aggregation", "pooling", "hidden", "layers", "lr", "dropout", "input_dropout", "batch",
          "weight_decay", "norm", "jk", "head"]
TYPES = {"hidden": int, "layers": int, "head": int, "jk": lambda v: str(v) == "True", "lr": float,
         "dropout": float, "input_dropout": float, "batch": float, "weight_decay": float}


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def read_job(path):
    with open(path) as f:
        return json.load(f)


def seeds_of(paths):
    """The rows of these CSVs (one per seed), or None."""
    parts = [pd.read_csv(p, on_bad_lines="skip") for p in paths if os.path.exists(p)]
    if not parts:
        return None
    df = pd.concat(parts).dropna(subset=["seed", "val_f1", "test_f1"])
    df["seed"] = df["seed"].astype(int)
    return df.drop_duplicates("seed", keep="last")


def search_candidates(name):
    """[(id, hps, old_val, csvs)] of the TOP_K complete trials of the dataset's existing search."""
    out = []
    if name in REAL:
        trials = pd.read_csv(join("results", "hpo_copies", "trials.csv"), float_precision="round_trip")
        trials = trials[(trials["dataset"] == name) & (trials["state"] == "COMPLETE")]
        for _, r in trials.sort_values("value", ascending=False).head(TOP_K).iterrows():
            p = {k: TYPES.get(k, str)(r[k]) for k in PARAMS}
            p["coloring"] = COLORING
            # 10 seeds already run only when the search's own coloring was I_O
            csvs = [join("results", "hpo_copies", name, "colors", "trials", f"{int(r['trial'])}.csv")] \
                if r["coloring"] == COLORING else []
            out.append((f"search_{int(r['trial'])}", rh.trial_hps(name, "colors", p), round(100 * r["value"], 2),
                        csvs))
    else:
        trials = pd.read_csv(join("results", "hpo", "trials.csv"))
        trials = trials[(trials["dataset"] == name) & (trials["setup"] == "colors_fair")
                        & (trials["state"] == "COMPLETE")]
        d = join("results", "hpo", name, "colors_fair")
        for _, r in trials.sort_values("value", ascending=False).head(TOP_K).iterrows():
            t = int(r["trial"])
            out.append((f"search_{t}", read_job(join(d, "jobs", f"{t}_trial.json"))["hps"],
                        round(100 * r["value"], 2), [join(d, "trials", f"{t}.csv")]))
    return out


def deep_candidates(name):
    path = join("results", "hpo_deep", "trials.csv")
    if not os.path.exists(path):
        return []
    trials = pd.read_csv(path)
    trials = trials[(trials["dataset"] == name) & (trials["state"] == "COMPLETE")]
    d = join("results", "hpo_deep", name, "colors")
    return [(f"deep_{int(r['trial'])}", read_job(join(d, "jobs", f"{int(r['trial'])}_trial.json"))["hps"],
             round(100 * r["value"], 2), [join(d, "trials", f"{int(r['trial'])}.csv")])
            for _, r in trials.sort_values("value", ascending=False).head(DEEP_K).iterrows()]


def candidates(name, with_deep):
    """{id: {"hps", "old_val", "csvs"}}, identical hps kept once (first id wins)."""
    jobs = [read_job(p) for p in PAPER[name]]
    found = [("paper", jobs[0]["hps"], None, [j["csv"] for j in jobs])]
    found += search_candidates(name)
    if name == "em_user":
        grid = join("results", "em_user_grid", "jobs")
        for f in sorted(os.listdir(grid)):
            if f.endswith(".json"):
                job = read_job(join(grid, f))
                found.append((f"grid_{f[:-5]}", job["hps"], None, [job["csv"]]))
    if with_deep:
        found += deep_candidates(name)
    out, seen = {}, set()
    for cid, hps, old_val, csvs in found:
        key = json.dumps(hps, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out[cid] = {"hps": hps, "old_val": old_val, "csvs": csvs}
    return out


# ---------------------------------------------------------------------------
# Folds and one job (child process)
# ---------------------------------------------------------------------------

def cv_split(prep, name, fold, n_folds):
    """prep with GLASS's train + val (seed 0's split) dealt into n_folds: fold `fold` is the
    validation, the rest train; the test set as is."""
    base = glass_split(prep, name, 0)["split"]
    pool = torch.nonzero(base < 2).flatten()
    g = torch.Generator().manual_seed(FOLD_SEED)
    pool = pool[torch.randperm(len(pool), generator=g)]
    y = prep["y_hot"]
    if y.sum(1).max() <= 1:  # single-label: stratified, by dealing each class in turn
        pool = pool[torch.argsort(y[pool].argmax(1), stable=True)]
    fold_of = torch.arange(len(pool)) % n_folds
    split = base.clone()
    split[pool] = torch.where(fold_of == fold, 1, 0)
    node_targets, node_masks = split_node_targets(split, prep["y_hot"], prep["member_node"], prep["member_sub"],
                                                  prep["n_nodes"])
    return {**prep, "split": split, "node_targets": node_targets, "node_masks": node_masks}


def run_job(job_path, data_root, epochs):
    """One candidate's folds (kind "cv") or seeds (kind "final"), skipping the ones in its CSV."""
    job = read_job(job_path)
    name, hps, path = job["dataset"], job["hps"], job["csv"]
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path, on_bad_lines="skip").dropna(subset=["seed", "val_f1"])["seed"].astype(int))
    todo = [s for s in job["runs"] if s not in done]
    if not todo:
        return
    start = time.time()
    prep = prepare(load_dataset(name, data_root))
    prep["name"] = name
    if hps.get("copies") or hps.get("count_skip"):
        prep["copy_edges"] = build_copy_edges(prep["subgraphs"], prep["graph_edges"], prep["n_nodes"])
    rh.build_colored_relations(prep, hps)  # run_hpo_copies' factored relations
    if hps["readout"] in ("pma", "transformer") and hps.get("pma_sabs", 0) > 0:
        prep["member_pairs"] = build_member_pairs(prep["member_sub"])
    print(f"[{name}] {job['kind']} {job['id']}: loaded in {time.time() - start:.1f}s, runs {todo}\n{hps}", flush=True)
    for k in todo:
        start = time.time()
        data = cv_split(prep, name, k, job["n_folds"]) if job["kind"] == "cv" else glass_split(prep, name, k)
        try:
            res = train(data, hps, epochs=epochs, seed=k)
        except RuntimeError as e:
            if not is_oom(e):
                raise
            print(f"[{name}] OOM on {k}", flush=True)
            append_row(path, make_row(name, hps, job["id"], k,
                                      {"train_f1": -1.0, "val_f1": -1.0, "test_f1": -1.0, "epochs": 0}, 0.0))
            return
        append_row(path, make_row(name, hps, job["id"], k, res, time.time() - start))
        free_memory()
        print(f"[{name}] {job['kind']} {job['id']} {k}: val {res['val_f1']:.4f} ({res['epochs']} epochs, "
              f"{time.time() - start:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

def load_candidates(root, name, args, smoke):
    """The dataset's candidates, fixed on the first run (candidates.json) so a resume sees the same
    ones; --with-deep adds the deep ones to it."""
    path = join(root, name, "candidates.json")
    cands = {}
    if os.path.exists(path):
        with open(path) as f:
            cands = json.load(f)
    if not cands or args.with_deep:
        fresh = candidates(name, args.with_deep)
        if smoke:
            fresh = dict(list(fresh.items())[:SMOKE["candidates"]])
        cands = {**fresh, **cands}
        os.makedirs(join(root, name), exist_ok=True)
        with open(path, "w") as f:
            json.dump(cands, f)
    return cands


def missing(path, runs):
    df = seeds_of([path])
    return runs if df is None else [r for r in runs if r not in set(df["seed"])]


def cv_table(root, name, cands, n_folds):
    """Per candidate with all folds: CV mean / std (%), best first."""
    rows = []
    for cid, c in cands.items():
        df = seeds_of([join(root, name, "cv", f"{cid}.csv")])
        if df is None or not set(range(n_folds)) <= set(df["seed"]):
            continue
        df = df[df["seed"] < n_folds]
        oom = bool((df["val_f1"] < 0).any())
        rows.append({"dataset": name, "candidate": cid, "cv_mean": -1.0 if oom else round(100 * df["val_f1"].mean(), 2),
                     "cv_std": round(100 * df["val_f1"].std(), 2), "old_val": c["old_val"], "oom": oom})
    return sorted(rows, key=lambda r: (-r["cv_mean"], r["candidate"]))


def final_seeds(root, name, cid, cand, n_seeds):
    """The chosen candidate's 10 seeds: from its own earlier runs when complete, else results/cv_select."""
    df = seeds_of(cand["csvs"])
    if df is not None and set(range(n_seeds)) <= set(df["seed"]):
        return df[df["seed"] < n_seeds], "earlier run"
    df = seeds_of([join(root, name, "final", f"{cid}.csv")])
    if df is not None and set(range(n_seeds)) <= set(df["seed"]):
        return df[df["seed"] < n_seeds], "this run"
    return None, None


def run_all(args, root, cfg):
    names = ORDER if args.dataset == "all" else [args.dataset]
    cands = {n: load_candidates(root, n, args, args.smoke) for n in names}
    # The children get physical GPU ids: the ones CUDA_VISIBLE_DEVICES allows, if it is set
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
        else [str(g) for g in range(torch.cuda.device_count())]
    slots = gpus[:args.max_parallel] or [None]
    running, failed = {}, set()

    def next_job():
        busy = {(r[2], r[3]) for r in running.values()}
        for n in names:  # CV first, slowest datasets first
            for cid, c in cands[n].items():
                path = join(root, n, "cv", f"{cid}.csv")
                runs = missing(path, list(range(cfg["folds"])))
                if runs and (n, cid) not in busy and (n, "cv", cid) not in failed:
                    return n, cid, "cv", c["hps"], runs, path
        for n in names:  # then each dataset's winner, once its CV is complete
            if any(r[2] == n for r in running.values()):
                continue
            table = cv_table(root, n, cands[n], cfg["folds"])
            if len(table) < len(cands[n]) or not table:
                continue
            cid = table[0]["candidate"]
            if final_seeds(root, n, cid, cands[n][cid], cfg["final_seeds"])[0] is not None:
                continue
            path = join(root, n, "final", f"{cid}.csv")
            runs = missing(path, list(range(cfg["final_seeds"])))
            if (n, "final", cid) not in failed:
                return n, cid, "final", cands[n][cid]["hps"], runs, path
        return None

    print(f"{len(slots)} at a time; candidates: { {n: len(c) for n, c in cands.items()} }", flush=True)
    while True:
        for slot in [i for i in range(len(slots)) if i not in running]:
            job = next_job()
            if job is None:
                break
            n, cid, kind, hps, runs, path = job
            d = join(root, n)
            for sub in ("jobs", "logs", kind):
                os.makedirs(join(d, sub), exist_ok=True)
            job_path = join(d, "jobs", f"{kind}_{cid}.json")
            with open(job_path, "w") as f:
                json.dump({"dataset": n, "id": cid, "kind": kind, "hps": hps, "runs": runs, "csv": path,
                           "n_folds": cfg["folds"]}, f)
            env = dict(os.environ)
            if slots[slot] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slots[slot]
            log = open(join(d, "logs", f"{kind}_{cid}.log"), "a")
            cmd = [sys.executable, os.path.abspath(__file__), "--run-job", job_path, "--data-root", args.data_root,
                   "--epochs", str(cfg["epochs"])]
            running[slot] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, n, cid, kind)
            print(f"  start {n} {kind} {cid} ({len(runs)} runs) on GPU {slots[slot]}", flush=True)
        if not running:
            break
        time.sleep(5)
        for slot, (proc, log, n, cid, kind) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            if proc.returncode != 0:
                failed.add((n, kind, cid))
                print(f"  FAILED {n} {kind} {cid} (exit {proc.returncode}) - see its log", flush=True)
            else:
                print(f"  done {n} {kind} {cid}", flush=True)
    if failed:
        print(f"{len(failed)} job(s) failed: {sorted(failed)}; rerun the same command to retry")
    collect(root, cfg, names)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def collect(root, cfg, names=ORDER):
    cv_rows, final_rows = [], []
    for n in names:
        path = join(root, n, "candidates.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            cands = json.load(f)
        table = cv_table(root, n, cands, cfg["folds"])
        cv_rows += table
        if not table or len(table) < len(cands):
            continue
        cid = table[0]["candidate"]
        df, source = final_seeds(root, n, cid, cands[cid], cfg["final_seeds"])
        paper = seeds_of(cands["paper"]["csvs"])
        row = {"dataset": n, "chosen": cid, "cv_mean": table[0]["cv_mean"],
               "paper_cv_mean": next((r["cv_mean"] for r in table if r["candidate"] == "paper"), None),
               "paper_test": None if paper is None else round(100 * paper[paper["seed"] < 10]["test_f1"].mean(), 2)}
        if df is not None:
            row.update({"test_mean": round(100 * df["test_f1"].mean(), 2),
                        "test_std": round(100 * df["test_f1"].std(), 2), "seeds_from": source})
        final_rows.append(row)
    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(join(root, "cv.csv"), index=False)
    if final_rows:
        final = pd.DataFrame(final_rows)
        final.to_csv(join(root, "final.csv"), index=False)
        print(final.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Configuration choice by 5-fold CV among existing candidates.")
    parser.add_argument("--dataset", default="all", choices=ORDER + ["all"])
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--with-deep", action="store_true", help="Add results/hpo_deep's best trials as candidates")
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="2 candidates, 2 folds, 15 epochs, results/cv_select_smoke/")
    parser.add_argument("--collect", action="store_true", help="Only rebuild cv.csv and final.csv")
    parser.add_argument("--run-job", help=argparse.SUPPRESS)  # internal: one candidate in this process
    args = parser.parse_args()

    if args.run_job:
        run_job(args.run_job, args.data_root, args.epochs)
        return
    root = RESULTS + ("_smoke" if args.smoke else "")
    cfg = ({"folds": SMOKE["folds"], "final_seeds": SMOKE["final_seeds"], "epochs": SMOKE["epochs"]} if args.smoke
           else {"folds": N_FOLDS, "final_seeds": FINAL_SEEDS, "epochs": args.epochs})
    if args.collect:
        collect(root, cfg)
    else:
        run_all(args, root, cfg)


if __name__ == "__main__":
    main()
