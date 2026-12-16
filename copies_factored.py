"""
Yuli Tshuva.
copies_factored.py - the copies graph's outside edges without building them.

In the copies graph (run_gpen_compare.copy_edge_kinds) graph edge u-v joins every
copy of u to every copy of v, except the pairs of one subgraph (the inside edges).
That is up to 1.3B edges on hpo_neuro. But a copy a of node u in subgraph A gets
over its outside edges

    sum over v in N(u) of (sum of all of v's copies)  -  sum over its inside edges

and the first term is the same for every copy of u: one sparse product with the
dataset's own graph. So every row's message is computed exactly, at the cost of
the plain graph plus the inside edges. Mean divides by counts got the same way,
gcn scales by degrees got the same way. Outside edges are split by the receiver
and the sender being in a subgraph ("m") or in none ("p"):
    Osub = mm, Onone = mp + pm + pp, Oin = mm + mp, Oout = pm + pp   (receiver, sender)
Inside (I*), sibling (S) and clique (C) edges are small and stay explicit lists.

Exact for RGCN with mean, sum or gcn aggregation (only the float summation order
differs). Not for attention (RGAT): its weight differs per edge.

graph_agg "sender_attn" is the attention that is exact here: a sender v gets the
weight w_v = exp(s_v), s_v = a_r . z_v (z_v = W_r h_v, a_r learned per color and
head), and a row reads (sum of w_v z_v) / (sum of w_v) over its edges. It is GAT
without the receiver's term, so both sums are plain sums like the mean's. Heads
(hps["attn_heads"]) are averaged; a_r starts at zero, so training starts from the
mean. s_v is bounded to [-5, 5] (5 tanh(s / 5)), so the weights stay within a
factor e^10 of each other and the outside-minus-inside subtraction stays accurate.
hps["attn_dropout"] drops a sender's weight in a training step (for all of its
receivers: there is no per-edge weight to drop).

More aggregations that are exact here, being sums as well:
  "sage": the mean, with every layer's output scaled to length 1 (GraphSAGE-mean: the
      self weight and the color weights are its two parts);
  "sgc": gcn with no norm, activation or dropout between the layers (a linear R-GCN);
  "gin": the sum, with a small MLP on each layer's output (ReLU and a linear layer
      after the color weights and the self weight, which are the MLP's first layer);
  "pna": the mean plus the standard deviation of the messages, each with its own
      weights per color (PNA without its max / min, which cannot be subtracted, and
      without its degree scalers). The std's weights start at zero (= the mean).
Real GAT (RGATLayer) needs the edges: hps["explicit_edges"] builds them, for the small graphs.
"""

# Imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import RGCNLayer, RGATLayer
from run_gpen_compare import KIND_GROUPS, copy_rows, copy_edge_kinds, build_copy_edges

OUTSIDE_KINDS = ("Osub", "Onone", "Oin", "Oout")
EXPLICIT_KINDS = ("Icopy", "Iplain", "S", "C")
M, P = 0, 1  # row classes: member of a subgraph (a copy or an unshared member), plain (in no subgraph)
SENDER_ATTN = "sender_attn"
GIN, PNA, SAGE, SGC = "gin", "pna", "sage", "sgc"
VAR_FLOOR = 1e-5  # variance below this counts as zero (the root's gradient blows up there)
SCORE_BOUND = 5.0
CELLS = {"Osub": [(M, M)], "Onone": [(M, P), (P, M), (P, P)], "Oin": [(M, M), (M, P)], "Oout": [(P, M), (P, P)]}


def expand(coloring):
    """The coloring's colors as lists of edge kinds."""
    return [[k for name in color for k in KIND_GROUPS.get(name, (name,))] for color in coloring]


def needs_factoring(hps):
    """Whether hps is a copies coloring with outside edges (the ones too big to build)."""
    return bool(hps.get("coloring")) and bool(hps.get("copies")) and not hps.get("explicit_edges") \
        and any(k in OUTSIDE_KINDS for color in expand(hps["coloring"]) for k in color)


class FactoredRelations:
    """
    Stands in for rel_edge_index: the relations of a copies coloring, with the
    outside edges kept as the graph plus per-relation cell counts.
    """

    def __init__(self, n_nodes, n_rows, node_of_row, row_class, adj, inside, explicit, cells, agg):
        self.n_nodes, self.n_rows = n_nodes, n_rows
        self.node_of_row, self.row_class = node_of_row, row_class
        self.adj, self.inside, self.explicit, self.cells, self.agg = adj, inside, explicit, cells, agg
        self.rows = [(row_class == c).nonzero(as_tuple=True)[0] for c in (M, P)]
        self.num_relations = len(explicit)
        ones = torch.ones(n_rows, 1, device=adj.device)
        self.in_deg = [self._sum(r, ones).squeeze(1) for r in range(self.num_relations)]
        self.src_scale = self.dst_scale = None
        if agg in ("gcn", SGC):
            # Every kind is symmetric, so a row's out-degree is its in-degree under the transposed cells
            out_deg = [self._sum(r, ones, transpose=True).squeeze(1) for r in range(self.num_relations)]
            self.src_scale = [torch.where(d > 0, d.rsqrt(), torch.zeros_like(d)) for d in out_deg]
            self.dst_scale = [torch.where(d > 0, d.rsqrt(), torch.zeros_like(d)) for d in self.in_deg]

    def to(self, device):
        moved = object.__new__(FactoredRelations)
        for k, v in vars(self).items():
            if torch.is_tensor(v):
                v = v.to(device)
            elif isinstance(v, list) and v and torch.is_tensor(v[0]):
                v = [t.to(device) for t in v]
            setattr(moved, k, v)
        return moved

    def _sum(self, r, z, transpose=False):
        """Sum of the messages z [n_rows, d] into every row over relation r's edges."""
        out = torch.zeros(self.n_rows, z.size(1), device=z.device, dtype=z.dtype)
        src, dst = self.explicit[r]
        if src.numel():
            out.index_add_(0, dst, z[src])
        cells = self.cells[r].t() if transpose else self.cells[r]
        for recv in (M, P):
            if not cells[recv].any():
                continue
            per_node = torch.zeros(self.n_nodes, z.size(1), device=z.device, dtype=z.dtype)
            for send in (M, P):
                c = int(cells[recv, send])
                if c:
                    rows = self.rows[send]
                    per_node.index_add_(0, self.node_of_row[rows], z[rows] * c if c != 1 else z[rows])
            adj = self.adj if self.adj.dtype == z.dtype else self.adj.to(z.dtype)
            gathered = torch.sparse.mm(adj, per_node)
            rows = self.rows[recv]
            out.index_add_(0, rows, gathered[self.node_of_row[rows]])
        c = int(cells[M, M])
        if c:
            # The pairs of one subgraph were counted above; they are inside edges, not outside ones
            out.index_add_(0, self.inside[1], -c * z[self.inside[0]])
        return out

    def aggregate(self, r, z):
        """Relation r's aggregated messages, as RGCNLayer computes them from the full edge list."""
        if self.agg in ("gcn", SGC):
            return self._sum(r, z * self.src_scale[r].unsqueeze(1)) * self.dst_scale[r].unsqueeze(1)
        out = self._sum(r, z)
        if self.agg in ("sum", GIN):
            return out
        deg = self.in_deg[r]
        return out * torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(1)

    def mean_std(self, r, z):
        """
        Relation r's mean and standard deviation of the messages z [n_rows, d]
        over every row's edges, both [n_rows, d]; zero for a row with no edges.
        """
        # In float64, for the outside-minus-inside and the E[z^2] - E[z]^2 subtractions
        z64 = z.double()
        sums = self._sum(r, torch.cat([z64, z64 * z64], dim=1))
        deg = self.in_deg[r].double()
        sums = sums * torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(1)
        mean, square = sums.chunk(2, dim=1)
        var = (square - mean * mean).clamp(min=VAR_FLOOR)
        std = torch.where(var > VAR_FLOOR, var.sqrt(), torch.zeros_like(var))
        return mean.to(z.dtype), std.to(z.dtype)

    def attend(self, r, z, w):
        """
        Relation r's sender attention: every row's (sum of w_v z_v) / (sum of w_v)
        over its edges, per head, then the heads' mean. z [n_rows, d], w [n_rows, heads] > 0.
        """
        n, d, heads = z.size(0), z.size(1), w.size(1)
        # In float64: the weights differ by up to e^(2 SCORE_BOUND), and in float32 the outside-minus-inside
        # subtraction then loses ~1e-3 of the largest values (checked on ppi_bp); in float64 it is exact
        z64, w64 = z.double(), w.double()
        num = self._sum(r, (w64.unsqueeze(2) * z64.unsqueeze(1)).reshape(n, heads * d)).view(n, heads, d)
        den = self._sum(r, w64)
        has = (self.in_deg[r] > 0).unsqueeze(1)
        # A row with edges has den >= e^-SCORE_BOUND unless attn_dropout dropped all its senders
        # (then num is ~0 too); the floor only keeps float noise from blowing up
        den = torch.where(has, den.clamp(min=0.5 * torch.exp(torch.tensor(-SCORE_BOUND)).item()),
                          torch.ones_like(den))
        return ((num / den.unsqueeze(2)).mean(1) * has).to(z.dtype)


def build_factored_relations(prep, hps):
    """
    The FactoredRelations of hps' coloring, cached in prep. Same return as
    run_gpen_compare.build_relations, with the FactoredRelations as the edge index.
    """
    agg = hps.get("graph_agg", "mean")
    key = (repr(hps["coloring"]), agg)
    cache = prep.setdefault("factored", {})
    if key not in cache:
        n_nodes, member_node = prep["n_nodes"], prep["member_node"]
        rep, shared = copy_rows(member_node, n_nodes)
        n_rows = n_nodes + int(shared.sum())
        node_of_row = torch.arange(n_rows)
        node_of_row[n_nodes:] = member_node[shared]
        row_class = torch.full((n_rows,), P, dtype=torch.long)
        row_class[member_node[shared].unique()] = -1  # a shared node's own row: replaced by its copies, no edges
        row_class[rep] = M
        if prep["copy_edges"] is None:
            prep["copy_edges"] = build_copy_edges(prep["subgraphs"], prep["graph_edges"], n_nodes)
        inside = rep[prep["copy_edges"][0]]
        inside = torch.cat([inside, inside.flip(0)], dim=1)
        colors = expand(hps["coloring"])
        kinds = {k for color in colors for k in color if k in EXPLICIT_KINDS}
        missing = kinds - set(prep["edge_kinds"])
        if missing:
            prep["edge_kinds"].update(copy_edge_kinds(prep, missing))
        explicit, cells = [], []
        for color in colors:
            lists = [prep["edge_kinds"][k] for k in color if k in EXPLICIT_KINDS]
            explicit.append(torch.cat(lists, dim=1) if lists else torch.empty(2, 0, dtype=torch.long))
            c = torch.zeros(2, 2, dtype=torch.long)
            for k in color:
                for recv, send in CELLS.get(k, []):
                    c[recv, send] += 1
            cells.append(c)
        a, b = prep["graph_edges"]
        adj = torch.sparse_coo_tensor(torch.stack([torch.cat([a, b]), torch.cat([b, a])]),
                                      torch.ones(2 * a.numel()), (n_nodes, n_nodes)).coalesce()
        cache[key] = FactoredRelations(n_nodes, n_rows, node_of_row, row_class, adj, inside, explicit, cells, agg)
    rel = cache[key]
    sum_relations = list(range(rel.num_relations)) if agg in ("sum", "gcn") else []
    return rel, torch.empty(0, dtype=torch.long), rel.num_relations, None, sum_relations


# ---------------------------------------------------------------------------
# Patches: the layers read a FactoredRelations; build_relations makes one
# ---------------------------------------------------------------------------

_rgcn_forward, _rgat_forward = RGCNLayer.forward, RGATLayer.forward


def sender_weights(layer, z, r):
    """The senders' attention weights w [n_rows, heads] for relation r of an RGCNLayer with layer.att."""
    s = SCORE_BOUND * torch.tanh(z @ layer.att[r].t() / SCORE_BOUND)
    w = torch.exp(s)
    if layer.training and layer.attn_dropout > 0:
        w = w * (torch.rand_like(w) >= layer.attn_dropout)
    return w


def add_sender_attention(gnn, heads, attn_dropout):
    """Give every RGCNLayer of gnn its score vectors a [relations, heads, out_dim], at zero (= the mean)."""
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.att = nn.Parameter(torch.zeros(layer.num_relations, heads, layer.out_dim))
            layer.attn_dropout = attn_dropout
    return gnn


def add_gin(gnn):
    """Give every RGCNLayer of gnn the rest of GIN's MLP, applied to the layer's output."""
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.update = nn.Sequential(nn.ReLU(), nn.Linear(layer.out_dim, layer.out_dim))
    return gnn


def add_pna(gnn):
    """Give every RGCNLayer of gnn the std's weights [relations, out_dim, out_dim], at zero (= the mean)."""
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.std_weight = nn.Parameter(torch.zeros(layer.num_relations, layer.out_dim, layer.out_dim))
    return gnn


def add_sage(gnn):
    """GraphSAGE's output scaling, on every RGCNLayer of gnn."""
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.unit_length = True
    return gnn


def add_sgc(gnn):
    """No norm, activation or dropout between gnn's layers."""
    gnn.linear = True
    for layer in gnn.modules():
        if isinstance(layer, RGCNLayer):
            layer.factored_only = True  # on an explicit edge list "sgc" would be read as the mean
    return gnn


def _messages(layer, rel, r, z):
    """Relation r's aggregated messages, by the layer's aggregation."""
    if getattr(layer, "att", None) is not None:
        return rel.attend(r, z, sender_weights(layer, z, r))
    if getattr(layer, "std_weight", None) is not None:
        mean, std = rel.mean_std(r, z)
        return mean + std @ layer.std_weight[r]
    return rel.aggregate(r, z)


def _factored_rgcn_forward(self, x, edge_index, edge_type, edge_weight=None):
    update = getattr(self, "update", None)
    unit_length = getattr(self, "unit_length", False)
    if not isinstance(edge_index, FactoredRelations):
        if update is not None or unit_length or getattr(self, "factored_only", False) \
                or getattr(self, "att", None) is not None or getattr(self, "std_weight", None) is not None:
            raise NotImplementedError("the added aggregations need a factored copies coloring")
        return _rgcn_forward(self, x, edge_index, edge_type, edge_weight)
    out = torch.zeros(x.size(0), self.out_dim, device=x.device)
    for r in range(self.num_relations):
        out += _messages(self, edge_index, r, x @ self.weight[r])
    if self.msg_dropout > 0:
        out = F.dropout(out, p=self.msg_dropout, training=self.training)
    if self.self_loop:
        out += x @ self.self_weight
    if update is not None:
        out = update(out)
    return F.normalize(out, dim=1) if unit_length else out


def _factored_rgat_forward(self, x, edge_index, *args, **kwargs):
    if isinstance(edge_index, FactoredRelations):
        raise NotImplementedError("attention is not exact on the factored copies graph")
    return _rgat_forward(self, x, edge_index, *args, **kwargs)


_run = {"hps": None}  # train() builds the relations, then the GNN: the GNN's aggregation settings


def patch():
    """Route copies colorings with outside edges through the factored relations."""
    import run_gpen_compare as rgc
    original, rgcn = rgc.build_relations, rgc.RGCN

    def build_relations(prep, hps):
        _run["hps"] = hps
        return build_factored_relations(prep, hps) if needs_factoring(hps) else original(prep, hps)

    def attn_rgcn(*args, **kwargs):
        gnn = rgcn(*args, **kwargs)
        hps = _run["hps"]
        agg = None if hps is None else hps.get("graph_agg")
        if agg == SENDER_ATTN:
            add_sender_attention(gnn, hps["attn_heads"], hps.get("attn_dropout", 0.0))
        elif agg == GIN:
            add_gin(gnn)
        elif agg == PNA:
            add_pna(gnn)
        elif agg == SAGE:
            add_sage(gnn)
        elif agg == SGC:
            add_sgc(gnn)
        return gnn

    rgc.build_relations, rgc.RGCN = build_relations, attn_rgcn
    RGCNLayer.forward = _factored_rgcn_forward
    RGATLayer.forward = _factored_rgat_forward
