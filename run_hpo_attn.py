"""
Yuli Tshuva.
run_hpo_attn.py - the paper's method (copies, factored) with sender attention as the
aggregation (copies_factored.py, graph_agg "sender_attn"), on the 4 real datasets.

Each dataset starts from its results/hpo_copies winner (final.csv): coloring, pooling,
norm, batch size and head stay as the winner's. The aggregation is fixed to sender
attention, and Optuna searches (SPACE) the attention's heads and dropout together with
the settings that interact with it: lr, dropout, input dropout, weight decay, hidden
size, layers and jumping knowledge. The first trial of each study is the winner itself
with attention (1 head, no attention dropout). Trials, seeds, pruning and the finalists
are run_hpo's (3 seeds a trial, top 3 on 10 seeds), so results/hpo_attn/final.csv
compares to results/hpo_copies/final.csv row by row.

Needs results/hpo_copies/final.csv and the winners' jobs/<trial>_final.json.

Usage (server, in cc/ with the venv active):
  python run_hpo_attn.py --dataset ppi_bp --smoke --max-parallel 4   # results/hpo_attn_smoke/
  python run_hpo_attn.py --max-parallel 4                            # rerun the same to resume
  python run_hpo_attn.py --collect
"""

# Imports
import run_hpo_copies  # noqa: F401 - the factored copies patches and run_hpo's copies settings
import copies_factored
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution, IntDistribution
from os.path import join
import copy
import json
import os
import pandas as pd

rh.__file__ = os.path.abspath(__file__)  # the trial children run this script, with the patches
rh.RESULTS = join("results", "hpo_attn")
SOURCE = join("results", "hpo_copies")
# Trials per study, sized for ~18 hours on 4 GPUs (a hpo_neuro seed takes ~10 minutes)
rh.TRIALS = {"hpo_neuro": 40, "hpo_metab": 80, "em_user": 60, "ppi_bp": 150}

SPACE = {"attn_heads": Cat([1, 2, 4, 8]),
         "attn_dropout": FloatDistribution(0.0, 0.5, step=0.1),
         "lr": FloatDistribution(1e-4, 1e-2, log=True),
         "dropout": FloatDistribution(0.0, 0.6, step=0.1),
         "input_dropout": FloatDistribution(0.0, 0.6, step=0.1),
         "weight_decay": Cat([0.0, 1e-5, 1e-4, 1e-3]),
         "hidden": Cat([32, 64, 128, 256]),
         "layers": IntDistribution(1, 3),
         "jk": Cat([True, False])}


def winner(name):
    """The dataset's results/hpo_copies winner: (trial number, hps)."""
    final = pd.read_csv(join(SOURCE, "final.csv"))
    trial = int(final[final["dataset"] == name]["trial"].iloc[0])
    with open(join(SOURCE, name, "colors", "jobs", f"{trial}_final.json")) as f:
        return trial, json.load(f)["hps"]


def winner_params(name):
    """The winner's settings as a point of SPACE, with attention at its simplest."""
    hps = winner(name)[1]
    return {"attn_heads": 1, "attn_dropout": 0.0, "lr": hps["lr"],
            "dropout": round(hps["gnn_dropout_rate"], 1), "input_dropout": round(hps["input_dropout"], 1),
            "weight_decay": hps["weight_decay"], "hidden": hps["gnn_hidden_dim"],
            "layers": hps["k_gnn_layers"], "jk": hps["jk"]}


def space(name, setup="colors"):
    return dict(SPACE)


def trial_hps(name, setup, p):
    """The winner's hps with sender attention and the sampled settings."""
    hps = copy.deepcopy(winner(name)[1])
    hidden, layers = p["hidden"], p["layers"]
    width = hidden * layers if p["jk"] else hidden
    hps.update({"graph_agg": copies_factored.SENDER_ATTN, "attn_heads": p["attn_heads"],
                "attn_dropout": p["attn_dropout"], "lr": p["lr"],
                "gnn_dropout_rate": p["dropout"], "msg_dropout": p["dropout"], "input_dropout": p["input_dropout"],
                "weight_decay": p["weight_decay"], "gnn_embedding_dim": hidden, "gnn_hidden_dim": hidden,
                "k_gnn_layers": layers, "jk": p["jk"],
                "pma_heads": next(h for h in (4, 2, 1) if width % h == 0)})
    return hps


def coloring_of(name, setup):
    """The winner's coloring, for final.csv."""
    return "_".join("".join(c) for c in winner(name)[1]["coloring"])


_load_study = rh.load_study


def load_study(root, name, setup, n_trials):
    """run_hpo's study; a new one gets the winner (with attention) as its first trial."""
    study = _load_study(root, name, setup, n_trials)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(winner_params(name))
    return study


rh.space = space
rh.trial_hps = trial_hps
rh.coloring_of = coloring_of
rh.load_study = load_study

if __name__ == "__main__":
    rh.main()
