"""
Yuli Tshuva.
run_gnn_types.py - which GNN layer is best on the copies graph when every type gets the same
search, and does the best one beat the configuration we have now. Fills a time budget.

Types (one Optuna study per dataset and type), all on the I_O copies coloring:
  ours  R-GCN with gcn / mean / sum aggregation (searched), from scratch like the others
  gat   RGAT on the datasets whose copies graph can be built (GAT_FITS); on the others sender
        attention stands in (copies_factored.py: GAT without the receiver's term)
  gin   sum + MLP            sage  mean + output scaled to length 1
  sgc   gcn with nothing between the layers (a linear R-GCN; every layer keeps its weights)

Step 1, search: the same wide space for every type (space_of), no start configurations. A trial is
run_hpo_cv's 10 CV runs (run k: repeat k // 5, fold k % 5, training seed k; median pruning on
run 0). Next trial: the dataset furthest below its share of the GPU time (SHARES), in it the type
with the fewest trials, so a dataset's types stay level; CAPS is the most trials per type. At the
end every type of a dataset counts its first N finished trials, N = the fewest over the types.
Step 2, fresh folds: each type's best trial, and our current configuration, on runs 10-19: two fold
assignments of the same data that no search has used.
Step 3, test: each type's best trial on seeds 0-9 of GLASS's split. Reported, never used to choose.

Decision per dataset (final.csv): the challenger is the type with the best search CV; "adopt" when
its mean fresh difference to the current configuration (paired by run) is above the difference's
standard error.

Time: the first launch fixes the end (--hours, kept in deadline.json); no new trial is asked in the
last --reserve hours, which are for steps 2 and 3. Rerun the same command to resume.

Needs results/hpo_cv/ and results/cv_select/ (the current configurations).

Usage (server, in cc/ with the venv active):
  python run_gnn_types.py --smoke --max-parallel 4      # cut_ratio and em_user, results/gnn_types_smoke/
  CUDA_VISIBLE_DEVICES=0,1,2,3 python run_gnn_types.py --hours 95 --max-parallel 4
  python run_gnn_types.py --collect

Results (results/gnn_types/): <dataset>/<type>/{study.log, trials/, fresh/, test/, jobs/, logs/},
<dataset>/current/fresh/current.csv, trials.csv, types.csv (per dataset and type: trials, CV, fresh
folds, test), final.csv (per dataset: the decision).
"""

# Imports
import run_hpo_cv as cv  # the factored copies patches, the CV runs and em_user's recipes
import run_hpo_copies
import copies_factored as cf
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, IntDistribution
from os.path import join
import argparse
import json
import optuna
import os
import pandas as pd
import subprocess
import sys
import time
import torch

RESULTS = join("results", "gnn_types")
TYPES = ["ours", "gat", "gin", "sage", "sgc"]
GAT_FITS = ("ppi_bp", "coreness", "cut_ratio")  # the others' copies graphs have 35M-1.3B edges
DATASETS = ["hpo_neuro", "em_user", "hpo_metab", "cut_ratio", "ppi_bp", "coreness"]  # slowest first
SHARES = {"hpo_neuro": 34, "em_user": 26, "hpo_metab": 16, "cut_ratio": 10, "ppi_bp": 8, "coreness": 6}
CAPS = {"hpo_neuro": 40, "em_user": 100, "hpo_metab": 60}
DEFAULT_CAP = 150
POOLINGS = ["multistat", "mean", "sum", "size", "gated_attn"]  # max, transformer: never in an earlier top 20
CV_RUNS, FRESH_RUNS, TEST_SEEDS = list(range(10)), list(range(10, 20)), list(range(10))
MAX_FAILED = 5  # a type with this many crashed trials is stopped (and named), the rest go on
# Smoke: 2 trials a type of 2 runs, 2 fresh runs, 2 test seeds, 15 epochs
SMOKE = {"datasets": ["cut_ratio", "em_user"], "cap": 2, "cv": [0, 1], "fresh": [10, 11], "test": [0, 1], "epochs": 15}
DONE_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


# ---------------------------------------------------------------------------
# Space and hps
# ---------------------------------------------------------------------------

def space_of(name, kind):
    d = run_hpo_copies._space(name, "colors" if name in rh.REAL else "colors_fair")  # run_hpo's ranges
    del d["aggregation"]
    d["pooling"] = Cat(POOLINGS)
    d["layers"] = IntDistribution(1, 4)
    if kind == "ours":
        d["aggregation"] = Cat(["gcn", "mean", "sum"])
    if kind == "gat":
        d["heads"] = Cat([1, 2, 4])
        if name not in GAT_FITS:
            d["attn_dropout"] = FloatDistribution(0.0, 0.5, step=0.1)
    if kind != "gat" or name not in GAT_FITS:  # RGAT has no residual
        d["residual"] = Cat([False, True])
    if name == "em_user":
        d["recipe"] = Cat(["glass", "full"])
    return d


def trial_hps(name, kind, p):
    q = {k: v for k, v in p.items() if k not in ("heads", "attn_dropout")}
    if kind == "gat" and name in GAT_FITS:
        hps = cv.trial_hps(name, cv.SETUP, {**q, "aggregation": "attention"})
        hps.update({"explicit_edges": True, "num_heads": p["heads"]})
        return hps
    if kind == "gat":
        hps = cv.trial_hps(name, cv.SETUP, {**q, "aggregation": cf.SENDER_ATTN})
        hps.update({"attn_heads": p["heads"], "attn_dropout": p["attn_dropout"]})
        return hps
    return cv.trial_hps(name, cv.SETUP, q if kind == "ours" else {**q, "aggregation": kind})


def current(name):
    """Our configuration now, by CV: (hps, {"test_mean", "test_std"})."""
    if name == "hpo_metab":  # not in run_hpo_cv; run_cv_select's choice
        row = pd.read_csv(join("results", "cv_select", "final.csv")).set_index("dataset").loc[name]
        with open(join("results", "cv_select", name, "candidates.json")) as f:
            hps = json.load(f)[row["chosen"]]["hps"]
    else:
        row = pd.read_csv(join("results", "hpo_cv", "final.csv")).set_index("dataset").loc[name]
        with open(join("results", "hpo_cv", name, "colors", "jobs", f"{int(row['trial'])}_trial.json")) as f:
            hps = json.load(f)["hps"]
    return hps, {"test_mean": row["test_mean"], "test_std": row["test_std"]}


# ---------------------------------------------------------------------------
# Studies and files
# ---------------------------------------------------------------------------

def cap_of(cfg, name):
    return cfg["cap"] or CAPS.get(name, DEFAULT_CAP)


def load_study(root, name, kind, cfg):
    return cv._load_study(root, name, kind, cap_of(cfg, name))  # run_hpo's, without start configurations


def finished(study):
    return sorted(study.get_trials(deepcopy=False, states=DONE_STATES), key=lambda t: t.number)


def started(study):
    states = DONE_STATES + (optuna.trial.TrialState.RUNNING,)
    return len(study.get_trials(deepcopy=False, states=states))


def n_failed(study):
    return len(study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.FAIL]))


def read_csv(path):
    """The runs in a CSV (a row cut off mid-write is dropped), or None."""
    return cv.cvs.seeds_of([path])


def best_of(studies, name):
    """(N, {kind: best trial of the kind's first N finished trials, or None}); a stopped type is left out of N."""
    alive = [k for k in TYPES if n_failed(studies[(name, k)]) < MAX_FAILED and finished(studies[(name, k)])]
    n = min((len(finished(studies[(name, k)])) for k in alive), default=0)
    best = {}
    for k in TYPES:
        done = [t for t in finished(studies[(name, k)])[:n] if t.state == optuna.trial.TrialState.COMPLETE
                and not t.user_attrs.get("oom")]
        best[k] = min(done, key=lambda t: (-t.value, t.number)) if done and k in alive else None
    return n, best


def type_dir(root, name, kind):
    return rh.study_dir(root, name, kind)


def final_path(root, name, kind, step, number):
    return join(type_dir(root, name, kind), step, f"{number}.csv")


# ---------------------------------------------------------------------------
# Child processes
# ---------------------------------------------------------------------------

def run_child(job_path, data_root, epochs):
    with open(job_path) as f:
        job = json.load(f)
    if job["step"] != "test":
        rh.glass_split = cv.fold_split
    rh.run_trial(job_path, data_root, epochs)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

class Runner:
    """Runs jobs on the GPU slots; a job is a dict with step, name, kind, number, hps, seeds, csv, prune."""

    def __init__(self, args, root, cfg):
        self.args, self.root, self.cfg, self.running = args, root, cfg, {}
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        gpus = [g.strip() for g in visible.split(",") if g.strip()] if visible \
            else [str(g) for g in range(torch.cuda.device_count())]
        self.slots = [g for _ in range(args.jobs_per_gpu) for g in gpus][:args.max_parallel] or [None]

    def launch(self, slot, job):
        d = type_dir(self.root, job["name"], job["kind"])
        for sub in ("jobs", "logs", job["step"]):
            os.makedirs(join(d, sub), exist_ok=True)
        path = join(d, "jobs", f"{job['number']}_{job['step']}.json")
        with open(path, "w") as f:
            json.dump({"step": job["step"], "dataset": job["name"], "number": job["number"], "hps": job["hps"],
                       "seeds": job["seeds"], "csv": job["csv"], "prune_below": job.get("prune")}, f)
        env = dict(os.environ)
        if self.slots[slot] is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.slots[slot]
        log = open(join(d, "logs", f"{job['number']}_{job['step']}.log"), "a")
        cmd = [sys.executable, os.path.abspath(__file__), "--child", path, "--data-root", self.args.data_root,
               "--epochs", str(self.cfg["epochs"])]
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.running[slot] = (proc, log, job, time.time())
        print(f"  {time.strftime('%m-%d %H:%M')} {job['step']} {job['name']}/{job['kind']} {job['number']} "
              f"on GPU {self.slots[slot]}", flush=True)

    def loop(self, next_job, on_done):
        """Keep the slots busy with next_job() until it gives None and everything ended."""
        while True:
            for slot in [i for i in range(len(self.slots)) if i not in self.running]:
                job = next_job()
                if job is None:
                    break
                self.launch(slot, job)
            if not self.running:
                return
            time.sleep(5)
            for slot, (proc, log, job, start) in list(self.running.items()):
                if proc.poll() is not None:
                    log.close()
                    del self.running[slot]
                    if proc.returncode != 0:
                        print(f"  FAILED {job['step']} {job['name']}/{job['kind']} {job['number']} "
                              f"(exit code {proc.returncode}) - see its log", flush=True)
                    on_done(job, proc.returncode != 0, time.time() - start)


def search(runner, studies, cfg, names, search_end):
    root = runner.root
    used = {n: 0.0 for n in names}  # GPU seconds so far, from the CSVs on a resume
    for n in names:
        for k in TYPES:
            for t in studies[(n, k)].get_trials(deepcopy=False):
                df = read_csv(rh.trial_csv(root, n, k, t.number))
                used[n] += 0.0 if df is None else float(df["seconds"].sum())
    orphans = [(n, k, t) for (n, k), st in studies.items()
               for t in st.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING])]
    stopped = set()

    def trial_job(n, k, t, prune):
        return {"step": "trials", "name": n, "kind": k, "number": t.number, "hps": t.user_attrs["hps"],
                "seeds": cfg["cv"], "csv": rh.trial_csv(root, n, k, t.number), "prune": prune, "trial": t}

    def open_types(n):
        return [k for k in TYPES if n_failed(studies[(n, k)]) < MAX_FAILED
                and started(studies[(n, k)]) < cap_of(cfg, n)]

    def next_job():
        if time.time() >= search_end:
            return None
        if orphans:
            n, k, t = orphans.pop(0)
            return trial_job(n, k, t, None)
        for n in names:
            for k in TYPES:
                if n_failed(studies[(n, k)]) >= MAX_FAILED and (n, k) not in stopped:
                    stopped.add((n, k))
                    print(f"  STOPPED {n}/{k}: {MAX_FAILED} crashed trials", flush=True)
        busy = {n: sum(time.time() - s for _, _, j, s in runner.running.values() if j["name"] == n) for n in names}
        todo = [n for n in names if open_types(n)]
        if not todo:
            return None
        n = min(todo, key=lambda n: (used[n] + busy[n]) / SHARES[n])
        k = min(open_types(n), key=lambda k: (started(studies[(n, k)]), TYPES.index(k)))
        trial = studies[(n, k)].ask(space_of(n, k))
        trial.set_user_attr("hps", trial_hps(n, k, trial.params))
        return trial_job(n, k, studies[(n, k)].get_trials(deepcopy=False)[trial.number],
                         rh.prune_threshold(studies[(n, k)]))

    def on_done(job, crashed, seconds):
        n, k = job["name"], job["kind"]
        outcome = rh.finish_trial(studies[(n, k)], root, n, k, job["trial"], len(cfg["cv"]), crashed)
        used[n] += seconds
        print(f"  done {n}/{k} trial {job['number']}: {outcome}", flush=True)

    runner.loop(next_job, on_done)


def final_jobs(root, studies, cfg, names):
    """Steps 2 and 3, all the fresh folds before any test seeds, slowest dataset first."""
    out = []
    for step, seeds in (("fresh", cfg["fresh"]), ("test", cfg["test"])):
        for n in names:
            picks = [(k, t.number, t.user_attrs["hps"]) for k, t in best_of(studies, n)[1].items() if t is not None]
            if step == "fresh":
                picks.append(("current", "current", current(n)[0]))
            for k, number, hps in picks:
                path = final_path(root, n, k, step, number)
                df = read_csv(path)
                if df is None or not set(seeds) <= set(df["seed"]):
                    out.append({"step": step, "name": n, "kind": k, "number": number, "hps": hps, "seeds": seeds,
                                "csv": path})
    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def stats(df, column, seeds):
    """(mean, std) in percent of the column over the seeds, (None, None) if some are missing or OOM."""
    if df is None or not set(seeds) <= set(df["seed"]):
        return None, None
    x = df[df["seed"].isin(seeds)][column]
    return (None, None) if (x < 0).any() else (round(100 * x.mean(), 2), round(100 * x.std(), 2))


def collect(root, cfg, names, studies):
    trial_rows, type_rows, final_rows = [], [], []
    for n in names:
        count, best = best_of(studies, n)
        cur = read_csv(final_path(root, n, "current", "fresh", "current"))
        cur_fresh = stats(cur, "val_f1", cfg["fresh"])[0]
        cur_test = current(n)[1]
        for k in TYPES:
            for t in studies[(n, k)].get_trials(deepcopy=False):
                trial_rows.append({"dataset": n, "type": k, "trial": t.number, "state": t.state.name,
                                   "cv_mean": None if t.value is None else round(100 * t.value, 2), **t.params})
            t = best[k]
            row = {"dataset": n, "type": k, "layer": "sender_attn" if k == "gat" and n not in GAT_FITS else k,
                   "trials_counted": count, "finished": len(finished(studies[(n, k)])),
                   "crashed": n_failed(studies[(n, k)]),
                   "trial": None if t is None else t.number,
                   "cv_mean": None if t is None else round(100 * t.value, 2), "cur_fresh_mean": cur_fresh}
            if t is not None:
                fresh = read_csv(final_path(root, n, k, "fresh", t.number))
                row["fresh_mean"] = stats(fresh, "val_f1", cfg["fresh"])[0]
                if row["fresh_mean"] is not None and cur_fresh is not None:
                    a, b = (d[d["seed"].isin(cfg["fresh"])].set_index("seed")["val_f1"] for d in (fresh, cur))
                    diff = 100 * (a - b)
                    row["fresh_diff"], row["fresh_diff_se"] = round(diff.mean(), 2), round(diff.std() / len(diff) ** 0.5, 2)
                row["test_mean"], row["test_std"] = stats(read_csv(final_path(root, n, k, "test", t.number)),
                                                          "test_f1", cfg["test"])
                row.update({f"p_{a}": b for a, b in t.params.items()})
            type_rows.append(row)
        ranked = [r for r in type_rows if r["dataset"] == n and r["cv_mean"] is not None]
        if ranked:
            top = max(ranked, key=lambda r: r["cv_mean"])
            diff, se = top.get("fresh_diff"), top.get("fresh_diff_se")
            final_rows.append({"dataset": n, "challenger": top["layer"], "trials_per_type": count,
                               "cv_mean": top["cv_mean"], "fresh_mean": top.get("fresh_mean"),
                               "cur_fresh_mean": cur_fresh, "fresh_diff": diff, "fresh_diff_se": se,
                               "adopt": None if diff is None else bool(diff > se),
                               "test_mean": top.get("test_mean"), "test_std": top.get("test_std"),
                               "cur_test_mean": cur_test["test_mean"], "cur_test_std": cur_test["test_std"]})
    for rows, file in ((trial_rows, "trials.csv"), (type_rows, "types.csv"), (final_rows, "final.csv")):
        if rows:
            pd.DataFrame(rows).to_csv(join(root, file), index=False)
    if type_rows:
        cols = ["dataset", "layer", "trials_counted", "crashed", "cv_mean", "fresh_mean", "fresh_diff",
                "fresh_diff_se", "test_mean", "test_std"]
        print(pd.DataFrame(type_rows).reindex(columns=cols).to_string(index=False))
    if final_rows:
        print(pd.DataFrame(final_rows).to_string(index=False), flush=True)


def end_time(root, hours):
    """When everything should be done: fixed by the first launch."""
    path = join(root, "deadline.json")
    if not os.path.exists(path):
        os.makedirs(root, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"end": time.time() + 3600 * hours}, f)
    with open(path) as f:
        return json.load(f)["end"]


def main():
    parser = argparse.ArgumentParser(description="The GNN types, the same search for each, within a time budget.")
    parser.add_argument("--hours", type=float, default=95, help="Time budget, from the first launch")
    parser.add_argument("--reserve", type=float, default=16, help="The last hours, kept for the fresh folds and the test")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=cv.EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="Every step, 2 trials a type, results/gnn_types_smoke/")
    parser.add_argument("--smoke-datasets", nargs="+", default=SMOKE["datasets"], choices=DATASETS)
    parser.add_argument("--collect", action="store_true", help="Only rebuild the summaries")
    parser.add_argument("--child", help=argparse.SUPPRESS)  # internal: one job in this process
    args = parser.parse_args()
    if args.child:
        run_child(args.child, args.data_root, args.epochs)
        return
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        epochs = min(args.epochs, SMOKE["epochs"])
        root, names = RESULTS + "_smoke", args.smoke_datasets
        cfg = {"cap": SMOKE["cap"], "cv": SMOKE["cv"], "fresh": SMOKE["fresh"], "test": SMOKE["test"], "epochs": epochs}
    else:
        root, names = RESULTS, DATASETS
        cfg = {"cap": None, "cv": CV_RUNS, "fresh": FRESH_RUNS, "test": TEST_SEEDS, "epochs": args.epochs}
    for n in names:
        current(n)  # a missing results file shows up now, not after the search
    studies = {(n, k): load_study(root, n, k, cfg) for n in names for k in TYPES}
    if not args.collect:
        end = end_time(root, args.hours)
        search_end = end - 3600 * args.reserve
        runner = Runner(args, root, cfg)
        print(f"{len(runner.slots)} at a time; search until {time.strftime('%m-%d %H:%M', time.localtime(search_end))}, "
              f"all done by about {time.strftime('%m-%d %H:%M', time.localtime(end))}", flush=True)
        search(runner, studies, cfg, names, search_end)
        jobs = final_jobs(root, studies, cfg, names)
        runner.loop(lambda: jobs.pop(0) if jobs else None, lambda job, crashed, seconds: None)
    collect(root, cfg, names, studies)


if __name__ == "__main__":
    main()
