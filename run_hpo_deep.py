"""
Yuli Tshuva.
run_hpo_deep.py - do more layers help the paper's method? I_O copies on all 8 datasets,
each starting from the configuration the paper reports (WINNERS), with 4-6 layers.

Everything of the winner stays (aggregation, pooling, hidden size, batch, norm, head,
start vector) except: layers 4-6, jumping knowledge on, a residual switch (each layer's
input added to its output, models.RGCN residual), and the lr and dropout, which depth
moves. The first two trials of each study are the winner's lr and dropout at 4 layers,
with and without the residual. Trials, seeds, pruning and finalists are run_hpo's (3
seeds a trial, top 3 on 10 seeds, test never used for selection). final.csv adds the
winner's own 10-seed val / test (base_val, base_test), so a deep model counts only if
its val beats base_val.

Usage (server, in cc/ with the venv active):
  python run_hpo_deep.py --dataset cut_ratio --smoke --max-parallel 4   # results/hpo_deep_smoke/
  python run_hpo_deep.py --max-parallel 4                               # rerun the same to resume
  python run_hpo_deep.py --collect
"""

# Imports
import run_hpo_copies  # noqa: F401 - the factored copies patches and the copies relations
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, IntDistribution
from os.path import join
import copy
import json
import os
import pandas as pd

rh.__file__ = os.path.abspath(__file__)  # the trial children run this script, with the patches
rh.RESULTS = join("results", "hpo_deep")
rh.SETUPS = {"colors": {"real": "I_O", "synthetic": "I_O"}}
# All 8 (run_hpo_copies keeps only the real ones); longest seeds first
rh.ORDER = ["hpo_neuro", "hpo_metab", "em_user", "ppi_bp", "coreness", "density", "component", "cut_ratio"]
rh.TRIALS = {"hpo_neuro": 20, "hpo_metab": 30, "em_user": 30, "ppi_bp": 40}
rh.DEFAULT_TRIALS = 40  # the synthetic datasets

# The jobs of the configurations in the paper's table (I_O, 10 seeds each)
WINNERS = {"hpo_neuro": [join("results", "coloring_check", "hpo_neuro", "jobs", f"seeds_{s}.json")
                         for s in ("0-4", "5-9")],
           "hpo_metab": [join("results", "hpo_copies", "hpo_metab", "colors", "jobs", "142_final.json")],
           "em_user": [join("results", "em_user_grid", "jobs", "full__gcn__mean__h128.json")],
           "ppi_bp": [join("results", "coloring_check", "ppi_bp", "jobs", "seeds_0-9.json")],
           **{n: [join("results", "hpo", n, "colors_fair", "jobs", f"{t}_final.json")]
              for n, t in [("coreness", 299), ("density", 266), ("component", 0), ("cut_ratio", 134)]}}

SPACE = {"layers": IntDistribution(4, 6),
         "residual": Cat([True, False]),
         "lr": FloatDistribution(1e-4, 1e-2, log=True),
         "dropout": FloatDistribution(0.0, 0.6, step=0.1)}


def winner(name):
    """The winner's hps (the same in every job of it)."""
    with open(WINNERS[name][0]) as f:
        return json.load(f)["hps"]


def winner_scores(name):
    """The winner's 10-seed (val, test) means in %, from its jobs' CSVs."""
    rows = []
    for path in WINNERS[name]:
        with open(path) as f:
            csv = json.load(f)["csv"]
        if os.path.exists(csv):
            rows.append(pd.read_csv(csv, on_bad_lines="skip").dropna(subset=["seed", "val_f1", "test_f1"]))
    if not rows:
        return None, None
    df = pd.concat(rows).drop_duplicates("seed", keep="last")
    df = df[df["seed"] < 10]
    return round(100 * df["val_f1"].mean(), 2), round(100 * df["test_f1"].mean(), 2)


def space(name, setup="colors"):
    return dict(SPACE)


def trial_hps(name, setup, p):
    """The winner's hps, deep: the sampled layers / residual / lr / dropout, jumping knowledge on."""
    hps = copy.deepcopy(winner(name))
    tied = hps.get("msg_dropout") == hps["gnn_dropout_rate"]  # run_hpo ties them; em_user's grid did not
    width = hps["gnn_hidden_dim"] * p["layers"]
    hps.update({"k_gnn_layers": p["layers"], "jk": True, "residual": p["residual"], "lr": p["lr"],
                "gnn_dropout_rate": p["dropout"],
                "pma_heads": next(h for h in (4, 2, 1) if width % h == 0)})
    if tied:
        hps["msg_dropout"] = p["dropout"]
    if hps.get("node_input") == "one":
        hps["node_input_dim"] = hps["gnn_hidden_dim"]
    return hps


def winner_params(name, residual):
    hps = winner(name)
    return {"layers": 4, "residual": residual, "lr": hps["lr"], "dropout": round(hps["gnn_dropout_rate"], 1)}


_load_study = rh.load_study


def load_study(root, name, setup, n_trials):
    """run_hpo's study; a new one gets the winner at 4 layers (with and without residual) first."""
    study = _load_study(root, name, setup, n_trials)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(winner_params(name, True))
        study.enqueue_trial(winner_params(name, False))
    return study


_collect = rh.collect


def collect(root, cfg):
    """run_hpo's summaries, with the winner's own scores next to each final row."""
    _collect(root, cfg)
    path = join(root, "final.csv")
    if not os.path.exists(path):
        return
    final = pd.read_csv(path)
    scores = {n: winner_scores(n) for n in final["dataset"]}
    final["base_val"] = [scores[n][0] for n in final["dataset"]]
    final["base_test"] = [scores[n][1] for n in final["dataset"]]
    final.to_csv(path, index=False)
    print(final[["dataset", "trial", "layers", "residual", "val_mean", "base_val", "test_mean", "test_std",
                 "base_test"]].to_string(index=False))


rh.space = space
rh.trial_hps = trial_hps
rh.load_study = load_study
rh.collect = collect

if __name__ == "__main__":
    rh.main()
