"""
Yuli Tshuva.
subgraph_node.py - one extra node per subgraph in place of the pooling.

The copies graph gets one new node per subgraph, as its last rows. Two new colors:
  M : every member (copy, or unshared member) -> its subgraph's node
  B : the subgraph's node -> its members (optional, hps["sub_back"])
The prediction head reads the subgraph's node, so subgraph classification is node
classification and there is no pooling module.

In a GNN layer a node reads its neighbors as they were before that layer, so the
subgraph's node is one layer behind its members. The GNN therefore gets one layer
more than the members need (the caller adds it to k_gnn_layers): in the last layer
the subgraph's node reads the finished members.

M aggregates by hps["sub_agg"]: "mean", "sum" or "size" (the sum divided by
sqrt(subgraph size)), GLASS's three poolings. Every member row is in exactly one
subgraph, so B gives a member its subgraph node's message as is (divided by
sqrt(size) under gcn aggregation, its D^-1/2 A D^-1/2).

The subgraph nodes start from zeros. Every row gets one more input, a flag that is 1
on the subgraph nodes.

Works on the factored copies graph (copies_factored.py), so RGCN with mean, sum or
gcn aggregation. patch() hooks it into run_gpen_compare.train for hps["sub_node"];
any other hps runs as before.
"""

# Imports
import copy
import torch
import torch.nn as nn
from copies_factored import FactoredRelations

SUB_AGGS = ("mean", "sum", "size")


class SubNodeRelations(FactoredRelations):
    """A copies coloring's factored relations, then M and (with back) B. Rows: the base's, then one per subgraph."""

    def __init__(self, base, member_row, member_sub, n_subs, sub_agg, back):
        assert sub_agg in SUB_AGGS, sub_agg
        assert member_row.unique().numel() == member_row.numel(), "a member row in two subgraphs: not a copies graph"
        self.base, self.member_row, self.member_sub = base, member_row, member_sub
        self.n_subs, self.sub_agg, self.back = n_subs, sub_agg, back
        self.n_rows = base.n_rows + n_subs
        self.num_relations = base.num_relations + 1 + int(back)
        self.size = torch.bincount(member_sub, minlength=n_subs).clamp(min=1).float().unsqueeze(1)

    def to(self, device):
        moved = copy.copy(self)
        moved.base = self.base.to(device)
        for k in ("member_row", "member_sub", "size"):
            setattr(moved, k, getattr(self, k).to(device))
        return moved

    def aggregate(self, r, z):
        """Relation r's aggregated messages z [n_rows, d] into every row."""
        n, d = self.base.n_rows, z.size(1)
        if r < self.base.num_relations:
            # The copies graph's own relations: the subgraph nodes get nothing
            return torch.cat([self.base.aggregate(r, z[:n]), z.new_zeros(self.n_subs, d)])
        if r == self.base.num_relations:
            # M: each subgraph's node reads its members
            out = z.new_zeros(self.n_subs, d).index_add_(0, self.member_sub, z[self.member_row])
            if self.sub_agg == "mean":
                out = out / self.size
            elif self.sub_agg == "size":
                out = out / self.size.sqrt()
            return torch.cat([z.new_zeros(n, d), out])
        # B: each member reads its one subgraph's node
        msg = z[n:] / self.size.sqrt() if self.base.agg == "gcn" else z[n:]
        return torch.cat([z.new_zeros(n, d).index_copy_(0, self.member_row, msg[self.member_sub]),
                          z.new_zeros(self.n_subs, d)])


class SubNodeGNN(nn.Module):
    """
    A GNN run over the graph's rows plus the subgraph nodes. Returns the graph's
    rows, as train() expects, and keeps the subgraph nodes' rows in sub_h for
    SubNodeReadout.
    """

    def __init__(self, gnn):
        super().__init__()
        self.gnn = gnn  # built with one more input, the flag
        self.out_dim = gnn.out_dim
        self.sub_h = None

    def forward(self, x, relations, edge_type, edge_weight=None):
        n = x.size(0)
        flag = x.new_zeros(n + relations.n_subs, 1)
        flag[n:] = 1.0
        x = torch.cat([torch.cat([x, x.new_zeros(relations.n_subs, x.size(1))]), flag], dim=1)
        h = self.gnn(x, relations, edge_type, edge_weight)
        self.sub_h = h[n:]
        return h[:n]


class SubNodeReadout(nn.Module):
    """In place of a pooling: each subgraph's vector is its own node's vector, from the GNN's last forward."""

    def __init__(self, gnn):
        super().__init__()
        self.out_dim = gnn.out_dim
        self._gnn = (gnn,)  # in a tuple, so the GNN is not registered here and its weights are not counted twice

    def forward(self, h, color_indices, n_colors):
        return self._gnn[0].sub_h


# ---------------------------------------------------------------------------
# Patches on run_gpen_compare. train() builds the relations, then the GNN, then
# the readout; _run hands over between the three.
# ---------------------------------------------------------------------------

_run = {"on": False, "gnn": None}


def patch():
    """Call after copies_factored.patch(): the subgraph nodes sit on top of the factored relations."""
    import run_gpen_compare as rgc
    build_relations, rgcn, make_readout = rgc.build_relations, rgc.RGCN, rgc.make_gpen_readout

    def sub_build_relations(prep, hps):
        _run["on"], _run["gnn"] = bool(hps.get("sub_node")), None
        out = build_relations(prep, hps)
        if not _run["on"]:
            return out
        base, edge_type, _, weights, sum_relations = out
        if not isinstance(base, FactoredRelations):
            raise NotImplementedError("the subgraph node needs a factored copies coloring")
        member_row, _ = rgc.copy_rows(prep["member_node"], prep["n_nodes"])
        relations = SubNodeRelations(base, member_row, prep["member_sub"], prep["n_subs"], hps["sub_agg"],
                                     bool(hps.get("sub_back")))
        return relations, edge_type, relations.num_relations, weights, sum_relations

    def sub_rgcn(in_dim, **kwargs):
        if not _run["on"]:
            return rgcn(in_dim=in_dim, **kwargs)
        _run["gnn"] = SubNodeGNN(rgcn(in_dim=in_dim + 1, **kwargs))
        return _run["gnn"]

    def sub_make_readout(readout, dim, hps):
        if readout != "sub_node":
            return make_readout(readout, dim, hps)
        if _run["gnn"] is None:
            raise ValueError('readout "sub_node" needs hps["sub_node"] and the rgcn backbone')
        return SubNodeReadout(_run["gnn"])

    rgc.build_relations, rgc.RGCN, rgc.make_gpen_readout = sub_build_relations, sub_rgcn, sub_make_readout
