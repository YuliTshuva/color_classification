"""
Yuli Tshuva.
run_types_table.py - the GNN layer types (ours, GAT, GIN, SAGE, SGC) compared fairly, for report 15's
tables. Two searches, run at the same time on separate GPUs (--mode):

  narrow  every type starts from the paper's hyperparameters (found for our layer) and searches only
          close to them: layers +-1, hidden one size up / down, learning rate x0.5-x2, dropout and
          input dropout +-0.2, weight decay one step. The rest (pooling, norm, jumping knowledge,
          head, batch, residual, em_user's recipe, our aggregation) stays as in the paper. GAT also
          picks its heads (and on the big graphs its attention dropout). Trial 0 of each type is the
          paper's config with only the layer swapped. Table 1 (the advisor's question).
  wide    every type searches run_gnn_types' full space on its own, starting from its own 3 best
          configs of the earlier runs (results/types_wide/starts.json, built on the laptop from
          run_hpo_types and run_gnn_types). No assumption that hyperparameters carry over.

Both: one Optuna study per dataset and type (TPE); the types of a dataset get the same number of
trials. A trial is seeds 0-2 on GLASS's split, scored by mean validation micro-F1 (GLASS's own
validation: our CV folds mislead on hpo_*). Median pruning on seed 0 after 10 trials of a study.
Final (the last --reserve hours): each type's TOP trials (narrow: also trial 0) run seeds 3-9; the
type's winner is the one with the best mean validation over seeds 3-9. Test (seeds 0-9) is reported,
never used to choose. --combine builds table 2: per dataset and type the better winner of the two
searches by that validation, with where it came from.

Usage (server, project folder, venv active), two tmux sessions:
  python run_types_table.py --mode narrow --smoke --max-parallel 2
  CUDA_VISIBLE_DEVICES=0,1 python run_types_table.py --mode narrow --hours 48 --max-parallel 2
  CUDA_VISIBLE_DEVICES=2,3 python run_types_table.py --mode wide --hours 48 --max-parallel 2
  python run_types_table.py --combine            # after both: results/types_table.csv
The first launch of a mode fixes its end time (deadline.json); rerun the same command to resume.

Results: results/types_<mode>/<dataset>/<type>/{study.log, trials/, jobs/, logs/}, trials.csv,
final.csv (per dataset and type: trials, winner, validation on seeds 3-9, test; narrow also the
swap-only trial).
"""

# Imports
import run_gnn_types as gt  # its imports apply the factored copies patches and the layer types
import run_hpo_cv as cv
import run_hpo as rh
from run_gpen_compare import GLASS_CONFIGS
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, IntDistribution
from os.path import join, exists
import argparse
import json
import math
import optuna
import os
import pandas as pd
import subprocess
import sys
import time
import torch

TYPES = gt.TYPES  # ours, gat, gin, sage, sgc
DATASETS = ["hpo_neuro", "em_user", "hpo_metab", "cut_ratio", "ppi_bp", "coreness"]  # slowest first
SHARES = {"hpo_neuro": 30, "em_user": 22, "hpo_metab": 20, "cut_ratio": 10, "ppi_bp": 10, "coreness": 8}
CAP = 150  # most trials per dataset and type
TOP = 2  # finalists per type
SEARCH_SEEDS, FINAL_SEEDS = [0, 1, 2], [3, 4, 5, 6, 7, 8, 9]
SMOKE = {"datasets": ["cut_ratio"], "cap": 2, "search": [0], "final": [1], "top": 1, "epochs": 15}
DONE_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
PAPER_STARTS = join("results", "hpo_types", "starts.json")  # [0] is the paper's config
WIDE_STARTS = join("results", "types_wide", "starts.json")
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4, 1e-3]


# ---------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------

def paper_params(name):
    """The paper's config as run_gnn_types' params (checked to rebuild the exact hps)."""
    with open(PAPER_STARTS) as f:
        h = json.load(f)[name][0]["hps"]
    p = {"pooling": h["readout"], "hidden": h["gnn_hidden_dim"], "layers": h["k_gnn_layers"], "lr": h["lr"],
         "dropout": round(h["gnn_dropout_rate"], 1), "input_dropout": round(h["input_dropout"], 1),
         "batch": h["batch_size"] / GLASS_CONFIGS[name]["batch_size"] if h.get("batch_size") else 1.0,
         "weight_decay": h["weight_decay"], "norm": h["norm"] or "none", "jk": h["jk"],
         "head": h["color_mlp_hidden_dims"], "aggregation": h["graph_agg"], "residual": h.get("residual", False)}
    if name == "em_user":
        p["recipe"] = "glass" if h.get("batch_size") else "full"
    return p


def neighbours(choices, value):
    i = list(choices).index(value)
    return list(choices)[max(0, i - 1):i + 2]


def narrow_space(name, kind):
    """run_gnn_types' space for this type, cut down to the paper's values and their neighbours."""
    p, wide = paper_params(name), gt.space_of(name, kind)
    out = {}
    for k, dist in wide.items():
        if k == "hidden":
            out[k] = Cat(neighbours(dist.choices, p[k]))
        elif k == "layers":
            out[k] = IntDistribution(max(dist.low, p[k] - 1), min(dist.high, p[k] + 1))
        elif k == "lr":
            out[k] = FloatDistribution(p[k] / 2, p[k] * 2, log=True)
        elif k in ("dropout", "input_dropout"):
            out[k] = FloatDistribution(round(max(0.0, p[k] - 0.2), 1), round(min(0.6, p[k] + 0.2), 1), step=0.1)
        elif k == "weight_decay":
            out[k] = Cat(neighbours(WEIGHT_DECAYS, p[k]))
        elif k in ("heads", "attn_dropout"):
            out[k] = dist  # GAT's own, nothing in the paper to start from
        else:
            out[k] = Cat([p[k]])  # fixed at the paper's value
    return out


def swap_params(name, kind):
    """Trial 0 of a narrow study: the paper's params, only the layer swapped."""
    p = paper_params(name)
    out = {k: p[k] for k in narrow_space(name, kind) if k in p}
    if kind == "gat":
        out["heads"] = 1
        if "attn_dropout" in narrow_space(name, kind):
            out["attn_dropout"] = 0.0
    return out


def space(mode, name, kind):
    return narrow_space(name, kind) if mode == "narrow" else gt.space_of(name, kind)


def suggest(trial, key, dist):
    if isinstance(dist, Cat):
        return trial.suggest_categorical(key, dist.choices)
    if isinstance(dist, FloatDistribution):
        return trial.suggest_float(key, dist.low, dist.high, step=dist.step, log=dist.log)
    return trial.suggest_int(key, dist.low, dist.high, step=dist.step, log=dist.log)


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------

def study_dir(root, name, kind):
    return join(root, name, kind)


def trial_csv(root, name, kind, number):
    return join(study_dir(root, name, kind), "trials", f"{number}.csv")


def load_studies(mode, root, names):
    starts = None
    if mode == "wide":
        with open(WIDE_STARTS) as f:
            starts = json.load(f)
    out = {}
    for name in names:
        for kind in TYPES:
            d = study_dir(root, name, kind)
            os.makedirs(join(d, "trials"), exist_ok=True)
            sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, constant_liar=True, n_startup_trials=8)
            study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"{name}_{kind}",
                                        storage=rh.make_storage(join(d, "study.log")), load_if_exists=True)
            if not study.get_trials(deepcopy=False):
                if mode == "narrow":
                    study.enqueue_trial(swap_params(name, kind), user_attrs={"start": "swap"})
                else:
                    for s in starts[name][kind]:
                        study.enqueue_trial(s["params"], user_attrs={"start": s["label"]})
            out[(name, kind)] = study
    return out


def ranked(study):
    done = [t for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
            if not t.user_attrs.get("oom")]
    return sorted(done, key=lambda t: (-t.value, t.number))


def finalists(mode, study, top):
    picks = ranked(study)[:top]
    if mode == "narrow":
        swap = [t for t in study.get_trials(deepcopy=False) if t.user_attrs.get("start") == "swap"
                and t.state == optuna.trial.TrialState.COMPLETE and not t.user_attrs.get("oom")]
        picks += [t for t in swap if t.number not in [p.number for p in picks]]
    return picks


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class Runner:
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
        print(f"  {time.strftime('%m-%d %H:%M')} {jb['step']} {jb['dataset']}/{jb['kind']} {jb['number']} "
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
                        print(f"  FAILED {jb['step']} {jb['dataset']}/{jb['kind']} {jb['number']} "
                              f"(exit code {proc.returncode}) - see its log", flush=True)
                    on_done(jb, proc.returncode != 0, time.time() - start)


def trial_job(root, name, kind, t, seeds, step, prune=None):
    return {"step": step, "dataset": name, "kind": kind, "number": t.number, "hps": t.user_attrs["hps"],
            "seeds": seeds, "csv": trial_csv(root, name, kind, t.number), "prune_below": prune,
            "dir": study_dir(root, name, kind), "trial": t}


def finish(study, root, name, kind, trial, n_seeds, crashed):
    """run_hpo.finish_trial: its layout root/<dataset>/<setup>/trials is this script's with setup = type."""
    return rh.finish_trial(study, root, name, kind, trial, n_seeds, crashed)


def search(mode, runner, root, names, cfg, studies, search_end, epochs):
    used = {n: 0.0 for n in names}
    for (n, k), st in studies.items():
        for t in st.get_trials(deepcopy=False):
            df = gt.read_csv(trial_csv(root, n, k, t.number))
            used[n] += 0.0 if df is None else float(df["seconds"].sum())
    orphans = [(n, k, t) for (n, k), st in studies.items()
               for t in st.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING])]

    def open_types(n):
        return [k for k in TYPES if gt.started(studies[(n, k)]) < cfg["cap"]]

    def next_job():
        if time.time() >= search_end:
            return None
        if orphans:
            n, k, t = orphans.pop(0)
            return trial_job(root, n, k, t, cfg["search"], "trials")
        todo = [n for n in names if open_types(n)]
        if not todo:
            return None
        busy = {n: sum(time.time() - s for _, _, j, s in runner.running.values() if j["dataset"] == n) for n in names}
        n = min(todo, key=lambda n: (used[n] + busy[n]) / SHARES.get(n, 1))
        k = min(open_types(n), key=lambda k: (gt.started(studies[(n, k)]), TYPES.index(k)))
        st = studies[(n, k)]
        trial = st.ask()
        params = {key: suggest(trial, key, dist) for key, dist in space(mode, n, k).items()}
        trial.set_user_attr("hps", gt.trial_hps(n, k, params))
        frozen = st.get_trials(deepcopy=False)[trial.number]
        return trial_job(root, n, k, frozen, cfg["search"], "trials", rh.prune_threshold(st))

    def on_done(jb, crashed, seconds):
        n, k = jb["dataset"], jb["kind"]
        outcome = finish(studies[(n, k)], root, n, k, jb["trial"], len(cfg["search"]), crashed)
        used[n] += seconds
        print(f"  done {n}/{k} trial {jb['number']}: {outcome}", flush=True)

    runner.loop(next_job, on_done, epochs)


def final_jobs(mode, root, names, cfg, studies):
    out = []
    for n in names:
        for k in TYPES:
            for t in finalists(mode, studies[(n, k)], cfg["top"]):
                df = gt.read_csv(trial_csv(root, n, k, t.number))
                if df is None or not set(cfg["final"]) <= set(df["seed"]):
                    out.append(trial_job(root, n, k, t, cfg["search"] + cfg["final"], "final"))
    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def seeds_of(root, name, kind, t, seeds):
    df = gt.read_csv(trial_csv(root, name, kind, t.number))
    if df is None:
        return None
    df = df[df["seed"].isin(seeds) & (df["val_f1"] >= 0)].set_index("seed").sort_index()
    return df if set(seeds) <= set(df.index) else None


def collect(mode, root, names, cfg, studies):
    trial_rows, final_rows = [], []
    every = cfg["search"] + cfg["final"]
    for n in names:
        for k in TYPES:
            st = studies[(n, k)]
            for t in st.get_trials(deepcopy=False):
                trial_rows.append({"dataset": n, "type": k, "trial": t.number, "state": t.state.name,
                                   "start": t.user_attrs.get("start"), "oom": t.user_attrs.get("oom"),
                                   "score": None if t.value is None else round(100 * t.value, 2), **t.params})
            row = {"dataset": n, "type": k,
                   "trials": len([t for t in st.get_trials(deepcopy=False) if t.state in DONE_STATES])}
            res = [(t, seeds_of(root, n, k, t, every)) for t in ranked(st)[:cfg["top"]]]
            res = [(t, df) for t, df in res if df is not None]
            if res:
                t, df = max(res, key=lambda v: v[1].loc[cfg["final"], "val_f1"].mean())
                row.update({"winner": t.number, "winner_start": t.user_attrs.get("start"),
                            "val": round(100 * df.loc[cfg["final"], "val_f1"].mean(), 2),
                            "test": round(100 * df["test_f1"].mean(), 2), "test_std": round(100 * df["test_f1"].std(), 2),
                            "hps": json.dumps(t.user_attrs["hps"])})
            if mode == "narrow":
                swap = [t for t in st.get_trials(deepcopy=False) if t.user_attrs.get("start") == "swap"]
                df = seeds_of(root, n, k, swap[0], every) if swap else None
                if df is not None:
                    row.update({"swap_val": round(100 * df.loc[cfg["final"], "val_f1"].mean(), 2),
                                "swap_test": round(100 * df["test_f1"].mean(), 2),
                                "swap_test_std": round(100 * df["test_f1"].std(), 2)})
            final_rows.append(row)
    for data, file in ((trial_rows, "trials.csv"), (final_rows, "final.csv")):
        if data:
            pd.DataFrame(data).to_csv(join(root, file), index=False)
    if final_rows:
        cols = ["dataset", "type", "trials", "swap_val", "swap_test", "val", "test", "test_std"]
        print(pd.DataFrame(final_rows).reindex(columns=cols).to_string(index=False), flush=True)


def combine():
    """Table 2: per dataset and type, the narrow or wide winner with the better validation (seeds 3-9)."""
    parts = []
    for mode, tag in (("narrow", "N"), ("wide", "W")):
        path = join("results", f"types_{mode}", "final.csv")
        if exists(path):
            df = pd.read_csv(path)
            df["source"] = tag
            parts.append(df)
    df = pd.concat(parts).dropna(subset=["val"])
    best = df.sort_values("val", ascending=False).drop_duplicates(["dataset", "type"]).sort_values(["dataset", "type"])
    cols = ["dataset", "type", "source", "val", "test", "test_std", "trials", "winner"]
    best[cols].to_csv(join("results", "types_table.csv"), index=False)
    print(best[cols].to_string(index=False))


def end_time(root, hours):
    path = join(root, "deadline.json")
    if not exists(path):
        os.makedirs(root, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"end": time.time() + 3600 * hours}, f)
    with open(path) as f:
        return json.load(f)["end"]


def main():
    parser = argparse.ArgumentParser(description="The layer types, narrow (around the paper) or wide search.")
    parser.add_argument("--mode", choices=["narrow", "wide"])
    parser.add_argument("--hours", type=float, default=48, help="Time budget, from the first launch")
    parser.add_argument("--reserve", type=float, default=10, help="The last hours, kept for the final seeds")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--data-root", default=join("data", "raw"))
    parser.add_argument("--epochs", type=int, default=cv.EPOCHS)
    parser.add_argument("--smoke", action="store_true", help="cut_ratio, 2 trials a type of 1 seed")
    parser.add_argument("--collect", action="store_true", help="Only rebuild the summaries")
    parser.add_argument("--combine", action="store_true", help="Table 2 from both modes' final.csv")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        rh.run_trial(args.child, args.data_root, args.epochs)  # GLASS's split
        return
    if args.combine:
        combine()
        return
    if args.mode is None:
        parser.error("--mode is needed")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root = join("results", f"types_{args.mode}")
    if args.smoke:
        root, names, epochs, reserve = root + "_smoke", SMOKE["datasets"], min(args.epochs, SMOKE["epochs"]), 0.0
        cfg = {"cap": SMOKE["cap"], "search": SMOKE["search"], "final": SMOKE["final"], "top": SMOKE["top"]}
    else:
        names, epochs, reserve = DATASETS, args.epochs, args.reserve
        cfg = {"cap": CAP, "search": SEARCH_SEEDS, "final": FINAL_SEEDS, "top": TOP}
    studies = load_studies(args.mode, root, names)
    runner = Runner(args)
    if not args.collect:
        end = end_time(root, 2.0 if args.smoke else args.hours)
        search_end = end - 3600 * reserve
        print(f"[{args.mode}] ends {time.strftime('%m-%d %H:%M', time.localtime(end))}; no new trial after "
              f"{time.strftime('%m-%d %H:%M', time.localtime(search_end))}", flush=True)
        search(args.mode, runner, root, names, cfg, studies, search_end, epochs)
        jobs = final_jobs(args.mode, root, names, cfg, studies)
        runner.loop(lambda: jobs.pop(0) if jobs else None, lambda *a: None, epochs)
    collect(args.mode, root, names, cfg, studies)
    if args.smoke and not args.collect:
        final = pd.read_csv(join(root, "final.csv"))
        ok = runner.failed == 0 and final["test"].notna().all()
        if args.mode == "narrow":
            ok = ok and final["swap_test"].notna().all()
        print("SMOKE PASSED" if ok else f"SMOKE FAILED ({runner.failed} jobs failed)", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
