"""
Yuli Tshuva.
run_hpo_subnode.py - run_hpo_copies' search on the 4 real datasets with a subgraph
node in place of the pooling (subgraph_node.py): one extra node per subgraph, linked
to its members, and the prediction head reads that node.

Against run_hpo_copies, the search space loses "pooling" and gets:
  sub_agg : how a subgraph's node aggregates its members: mean, sum or size
  back    : whether the members also read their subgraph's node
"layers" is still the number of layers the members get; the GNN runs one more, in
which the subgraph's node reads the finished members. Everything else (copies,
coloring choices, training, trials, seeds, selection) is run_hpo_copies as is, so
results/hpo_subnode/final.csv compares to results/hpo_copies/final.csv row by row.

Usage (server, in cc/ with the venv active):
  python run_hpo_subnode.py --dataset ppi_bp --smoke --max-parallel 4   # results/hpo_subnode_smoke/
  python run_hpo_subnode.py --max-parallel 4 --trials-scale 2          # rerun the same to resume
  python run_hpo_subnode.py --collect --trials-scale 2
"""

# Imports
import run_hpo_copies as rhc  # patches run_hpo: factored copies, the coloring as a param, no attention
import subgraph_node
subgraph_node.patch()
import run_hpo as rh
from optuna.distributions import CategoricalDistribution as Cat
from os.path import join
import os

rh.__file__ = os.path.abspath(__file__)  # the trial children run this script, with the patches
rh.RESULTS = join("results", "hpo_subnode")


def space(name, setup="colors"):
    d = rhc.space(name, setup)
    del d["pooling"]
    d["sub_agg"] = Cat(list(subgraph_node.SUB_AGGS))
    d["back"] = Cat([False, True])
    return d


def trial_hps(name, setup, p):
    """run_hpo_copies' trial_hps with the subgraph node as the readout and its one extra layer."""
    hps = rhc.trial_hps(name, setup, {**p, "pooling": "mean"})  # the pooling is replaced below
    hps.update({"readout": "sub_node", "sub_node": True, "sub_agg": p["sub_agg"], "sub_back": p["back"],
                "k_gnn_layers": p["layers"] + 1})
    return hps


rh.space = space
rh.trial_hps = trial_hps

if __name__ == "__main__":
    rh.main()
