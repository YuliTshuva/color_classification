"""
Yuli Tshuva.
toy_data.py - Dvora's toy datasets (data/raw/toy/, made by build_toy_splits.py): names and loading,
shared by run_toy.py (ours), s2n_toy.py (S2N) and glass_toy.py (GLASS).

A toy dataset is named <family>_<base>: family "role" (one role node per subgraph decides the label)
or "glass" (the label is read from the neighboring subgraphs), base one of the eight benchmark names
it is sized after (ppi_bp, ..., component). Files, in data/raw/toy/<family>/<base>/:
  edge_list.txt          "u v", each undirected edge once
  subgraphs.pth          "n1-n2-... <TAB> label <TAB> train|val|test", the one fixed split
  glass_embeddings.pth   [n_nodes, 64] GLASS's self-supervised node vectors (GNNEmb.py, no labels),
                         written by run_toy.py --embed; every method starts from them
  roles.txt              node types (not read by any method)
"""

# Imports
from os.path import join
import numpy as np
import os

FAMILIES = ["role", "glass"]
BASES = ["ppi_bp", "hpo_metab", "hpo_neuro", "em_user", "density", "cut_ratio", "coreness", "component"]
SYNTHETIC_BASES = ["density", "cut_ratio", "coreness", "component"]
IDS = [f"{f}_{b}" for f in FAMILIES for b in BASES]
SPLITS = {"train": 0, "val": 1, "test": 2}
EMB_FILE, EMB_DONE = "glass_embeddings.pth", "glass_embeddings.done"


def is_toy(name):
    return name in IDS


def family_of(name):
    return name.split("_", 1)[0]


def base_of(name):
    return name.split("_", 1)[1]


def dir_of(name, toy_root):
    return join(toy_root, family_of(name), base_of(name))


def read_toy(name, toy_root):
    """
    :return: dict with n_nodes, edges (np [E, 2], each pair once), subgraphs (list of node arrays,
             file order), labels (list of str), split (np, 0 train / 1 val / 2 test),
             emb_path (None before --embed)
    """
    d = dir_of(name, toy_root)
    edges = np.loadtxt(join(d, "edge_list.txt"), dtype=np.int64).reshape(-1, 2)
    subgraphs, labels, split = [], [], []
    with open(join(d, "subgraphs.pth")) as f:
        for line in f:
            nodes, label, sp = line.rstrip("\n").split("\t")
            subgraphs.append(np.array([int(x) for x in nodes.split("-")], dtype=np.int64))
            labels.append(label)
            split.append(SPLITS[sp])
    n_nodes = int(max(edges.max(), max(s.max() for s in subgraphs))) + 1
    emb = join(d, EMB_FILE)
    return {"n_nodes": n_nodes, "edges": edges, "subgraphs": subgraphs, "labels": labels,
            "split": np.array(split, dtype=np.int64), "emb_path": emb if os.path.exists(emb) else None}


def load_for_ours(name, data_root):
    """run_gpen_compare.load_dataset's form, for a toy dataset (data_root is data/raw)."""
    import torch
    ds = read_toy(name, join(data_root, "toy"))
    if ds["emb_path"] is None:
        raise FileNotFoundError(f"{name}: no {EMB_FILE}; run run_toy.py --embed first")
    feat = torch.load(ds["emb_path"], map_location="cpu").detach().float()
    assert feat.size(0) == ds["n_nodes"], f"{name}: {feat.size(0)} embedding rows, {ds['n_nodes']} nodes"
    edges = ds["edges"]
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return {"n_nodes": ds["n_nodes"], "edges": torch.from_numpy(edges.T.copy()),
            "subgraphs": [np.unique(s) for s in ds["subgraphs"]], "labels": [{l} for l in ds["labels"]],
            "split": ds["split"], "features": {"glass": feat}}
