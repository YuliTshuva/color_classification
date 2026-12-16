"""
Yuli Tshuva.
build_toy_splits.py - one fixed train/val/test split for Dvora's two toy families, saved in the
SubGNN real-dataset format so ours, GLASS and S2N all read the same files and the same split.

Input:  <src>/generated/<name>_{edges,nodes}.txt  (role-node family)
        <src>/GLASS/<name>_{edges,nodes}.txt      (GLASS family)
Output: data/raw/toy/<family>/<name>/edge_list.txt   "u v" per line
        data/raw/toy/<family>/<name>/subgraphs.pth   "n1-n2-... <TAB> label <TAB> train|val|test"
        data/raw/toy/<family>/<name>/roles.txt       copy of <name>_roles.txt
        data/raw/toy/split_summary.csv
Names use underscores (ppi-bp -> ppi_bp). Split: stratified by label, 80/10/10 (the SubGNN real
datasets' ratio), seed 0, made once. Background nodes (color -1) stay in the graph, in no subgraph.

Usage: python build_toy_splits.py --src C:/Users/yulit/Downloads/toydatasets
"""

# Imports
from os.path import join
import argparse
import numpy as np
import os
import pandas as pd
import shutil

FAMILIES = {"role": "generated", "glass": "GLASS"}
NAMES = ["ppi-bp", "hpo-metab", "hpo-neuro", "em-user", "density", "cut-ratio", "coreness", "component"]
FRACTIONS = (0.8, 0.1)  # train, val; test is the rest
SEED = 0


def stratified_split(labels, rng):
    split = np.empty(len(labels), dtype=object)
    for lab in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == lab))
        n_tr, n_va = int(round(FRACTIONS[0] * len(idx))), int(round(FRACTIONS[1] * len(idx)))
        split[idx[:n_tr]], split[idx[n_tr:n_tr + n_va]], split[idx[n_tr + n_va:]] = "train", "val", "test"
    return split


def build(src, out_root, family, folder, name, rng):
    nodes = pd.read_csv(join(src, folder, f"{name}_nodes.txt"), sep=" ")
    edges = pd.read_csv(join(src, folder, f"{name}_edges.txt"), sep=" ", header=None).to_numpy(np.int64)
    members = nodes[nodes["color"] >= 0].groupby("color")
    colors = sorted(members.groups)
    sub_nodes = [members.get_group(c)["node"].to_numpy() for c in colors]
    sub_label = np.array([members.get_group(c)["label"].iloc[0] for c in colors])
    assert all(members.get_group(c)["label"].nunique() == 1 for c in colors), f"{name}: mixed labels in a color"
    split = stratified_split(sub_label, rng)

    d = join(out_root, family, name.replace("-", "_"))
    os.makedirs(d, exist_ok=True)
    np.savetxt(join(d, "edge_list.txt"), edges, fmt="%d")
    with open(join(d, "subgraphs.pth"), "w") as f:
        for s, lab, sp in zip(sub_nodes, sub_label, split):
            f.write("-".join(map(str, s)) + f"\t{lab}\t{sp}\n")
    shutil.copy(join(src, folder, f"{name}_roles.txt"), join(d, "roles.txt"))
    counts = pd.Series(split).value_counts()
    return {"family": family, "dataset": name.replace("-", "_"), "nodes": len(nodes), "edges": len(edges),
            "subgraphs": len(colors), "classes": len(np.unique(sub_label)),
            **{k: int(counts.get(k, 0)) for k in ("train", "val", "test")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", default=join("data", "raw", "toy"))
    args = p.parse_args()
    rows = []
    for family, folder in FAMILIES.items():
        for name in NAMES:
            rng = np.random.default_rng(SEED)
            rows.append(build(args.src, args.out, family, folder, name, rng))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(join(args.out, "split_summary.csv"), index=False)


if __name__ == "__main__":
    main()
