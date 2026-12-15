"""
Borassi-style exact directed diameter on a complete input graph.

Purpose
-------
This script demonstrates how the finite-distance diameter of a directed graph
with multiple weakly connected components (WCCs) can be obtained following
the graph-scope logic of Borassi et al. (2015):

    1. split the input graph into all WCCs;
    2. compute the exact finite-distance directed diameter of every WCC that
       can still improve the current global lower bound;
    3. return the maximum WCC diameter.

For the exact diameter inside one WCC, this implementation uses core ideas
from ExactSumSweep:

    * a SumSweep-style lower-bound initialization;
    * SCC decomposition and one pivot per SCC;
    * the AllCCUpperBound dynamic program on the SCC condensation DAG
      (Algorithm 3 in Borassi et al.);
    * SingleCCUpperBound using a main SCC pivot and the induced SCC-DAG
      escape subgraphs (Lemma 4.2 / Algorithm 4);
    * repeated exact forward/backward BFS refinements until the current
      diameter lower bound is at least all forward upper bounds or all
      backward upper bounds.

This is a diameter-only reimplementation intended to make the WCC logic and
SingleCCUpperBound mechanism transparent. It is NOT a byte-for-byte
reproduction of the authors' original optimized ExactSumSweep code. In
particular, it uses a deterministic periodic scheduler instead of the paper's
full joint radius/diameter expected-utility controller. It remains exact because it
terminates only when a rigorous eccentricity upper-bound family certifies the
current diameter lower bound.

Reference
---------
M. Borassi, P. Crescenzi, M. Habib, W. A. Kosters, A. Marino, F. W. Takes,
"Fast diameter and radius BFS-based computation in (weakly connected)
real-world graphs: With an application to the six degrees of separation
games", Theoretical Computer Science 586 (2015) 59-80.
"""

import os
import time
import argparse

import numpy as np
import pandas as pd

from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------
# BFS kernels
# ---------------------------------------------------------------------------

@njit
def bfs_full(indptr, indices, n, source):
    """
    Exact directed BFS.

    Returns
    -------
    dist : int32 array
        dist[v] = d(source, v), or -1 if unreachable.
    ecc : int
        Reachable eccentricity of source.
    farthest : int
        One farthest reachable vertex.
    """
    dist = np.full(n, -1, dtype=np.int32)
    queue = np.empty(n, dtype=np.int32)

    head = 0
    tail = 1
    queue[0] = source
    dist[source] = 0

    ecc = 0
    farthest = source

    while head < tail:
        u = queue[head]
        head += 1
        du = dist[u]

        for p in range(indptr[u], indptr[u + 1]):
            v = indices[p]

            if dist[v] == -1:
                dv = du + 1
                dist[v] = dv
                queue[tail] = v
                tail += 1

                if dv > ecc:
                    ecc = dv
                    farthest = v

    return dist, ecc, farthest


@njit
def bfs_restricted_fill(
    indptr,
    indices,
    labels,
    component,
    source,
    out_dist,
    queue
):
    """
    BFS restricted to a single SCC.

    Distances are written into out_dist only for vertices in `component`.
    Since every vertex belongs to exactly one SCC, the same output array can
    be filled component by component without reinitializing it.
    """
    head = 0
    tail = 1

    queue[0] = source
    out_dist[source] = 0

    ecc = 0

    while head < tail:
        u = queue[head]
        head += 1
        du = out_dist[u]

        for p in range(indptr[u], indptr[u + 1]):
            v = indices[p]

            if labels[v] == component and out_dist[v] == -1:
                dv = du + 1
                out_dist[v] = dv
                queue[tail] = v
                tail += 1

                if dv > ecc:
                    ecc = dv

    return ecc


# ---------------------------------------------------------------------------
# SumSweep-style lower bound
# ---------------------------------------------------------------------------

def sumsweep_lower_bound(adj, adj_t, num_sweeps=4):
    """
    Diameter-oriented SumSweep initialization.

    The first source is the maximum-out-degree vertex, as suggested in the
    Borassi paper. Forward and backward sweeps are then alternated using the
    accumulated distance scores S_F and S_B.

    Returns a rigorous diameter lower bound together with the lower-bound
    arrays L_F and L_B used for SCC-pivot selection.
    """
    n = adj.shape[0]

    LF = np.zeros(n, dtype=np.int32)
    LB = np.zeros(n, dtype=np.int32)

    SF = np.zeros(n, dtype=np.int64)
    SB = np.zeros(n, dtype=np.int64)

    used_forward = np.zeros(n, dtype=bool)
    used_backward = np.zeros(n, dtype=bool)

    exact_forward = np.full(n, -1, dtype=np.int32)
    exact_backward = np.full(n, -1, dtype=np.int32)

    out_degree = np.diff(adj.indptr)
    source = int(np.argmax(out_degree))

    diameter_lb = 0
    best_pair = (source, source)

    # First forward sweep.
    dist, ecc, farthest = bfs_full(
        adj.indptr, adj.indices, n, source
    )
    used_forward[source] = True
    exact_forward[source] = ecc

    if ecc > diameter_lb:
        diameter_lb = int(ecc)
        best_pair = (source, int(farthest))

    finite = dist >= 0
    LB[finite] = np.maximum(LB[finite], dist[finite])
    SB[finite] += dist[finite].astype(np.int64)

    # Alternate backward / forward sweeps.
    for sweep in range(1, num_sweeps):

        if sweep % 2 == 1:
            # Backward BFS: distances in adj_t are d_G(v, source).
            scores = SB.copy()
            scores[used_backward] = -1
            source = int(np.argmax(scores))

            dist, ecc, farthest = bfs_full(
                adj_t.indptr, adj_t.indices, n, source
            )
            used_backward[source] = True
            exact_backward[source] = ecc

            if ecc > diameter_lb:
                diameter_lb = int(ecc)
                # In the original graph: farthest -> source.
                best_pair = (int(farthest), source)

            finite = dist >= 0
            LF[finite] = np.maximum(LF[finite], dist[finite])
            SF[finite] += dist[finite].astype(np.int64)

        else:
            scores = SF.copy()
            scores[used_forward] = -1
            source = int(np.argmax(scores))

            dist, ecc, farthest = bfs_full(
                adj.indptr, adj.indices, n, source
            )
            used_forward[source] = True
            exact_forward[source] = ecc

            if ecc > diameter_lb:
                diameter_lb = int(ecc)
                best_pair = (source, int(farthest))

            finite = dist >= 0
            LB[finite] = np.maximum(LB[finite], dist[finite])
            SB[finite] += dist[finite].astype(np.int64)

    return (
        diameter_lb,
        LF,
        LB,
        exact_forward,
        exact_backward,
        best_pair,
    )


# ---------------------------------------------------------------------------
# Condensation DAG and Borassi AllCCUpperBound
# ---------------------------------------------------------------------------

def topological_order(num_scc, dag_indptr, dag_dst):
    indegree = np.bincount(
        dag_dst,
        minlength=num_scc
    ).astype(np.int64)

    queue = np.empty(num_scc, dtype=np.int32)
    topo = np.empty(num_scc, dtype=np.int32)

    head = 0
    tail = 0

    for c in range(num_scc):
        if indegree[c] == 0:
            queue[tail] = c
            tail += 1

    count = 0

    while head < tail:
        c = int(queue[head])
        head += 1

        topo[count] = c
        count += 1

        for p in range(dag_indptr[c], dag_indptr[c + 1]):
            d = int(dag_dst[p])
            indegree[d] -= 1

            if indegree[d] == 0:
                queue[tail] = d
                tail += 1

    if count != num_scc:
        raise RuntimeError("The SCC condensation graph is not acyclic.")

    return topo


def build_scc_context(adj):
    """Precompute SCC and condensation-DAG structures used by upper bounds."""
    n = adj.shape[0]

    num_scc, labels = connected_components(
        adj,
        directed=True,
        connection="strong",
        return_labels=True
    )
    labels = labels.astype(np.int32, copy=False)

    scc_sizes = np.bincount(
        labels,
        minlength=num_scc
    ).astype(np.int32)

    vertex_order = np.argsort(labels, kind="stable")
    scc_offsets = np.zeros(num_scc + 1, dtype=np.int64)
    scc_offsets[1:] = np.cumsum(scc_sizes, dtype=np.int64)

    src_nodes = np.repeat(
        np.arange(n, dtype=np.int32),
        np.diff(adj.indptr)
    )
    dst_nodes = adj.indices.astype(np.int32, copy=False)

    src_scc = labels[src_nodes]
    dst_scc = labels[dst_nodes]
    cross = src_scc != dst_scc

    cross_src_nodes = src_nodes[cross]
    cross_dst_nodes = dst_nodes[cross]
    cross_src_scc = src_scc[cross].astype(np.int64)
    cross_dst_scc = dst_scc[cross].astype(np.int64)

    if cross_src_nodes.size > 0:
        pair_keys = cross_src_scc * np.int64(num_scc) + cross_dst_scc
        unique_keys, first_index = np.unique(pair_keys, return_index=True)

        dag_src = (unique_keys // num_scc).astype(np.int32)
        dag_dst = (unique_keys % num_scc).astype(np.int32)
        rep_u = cross_src_nodes[first_index].astype(np.int32)
        rep_v = cross_dst_nodes[first_index].astype(np.int32)

        dag_counts = np.bincount(dag_src, minlength=num_scc).astype(np.int64)
        dag_indptr = np.zeros(num_scc + 1, dtype=np.int64)
        dag_indptr[1:] = np.cumsum(dag_counts)

        # Reverse condensation adjacency and incoming original-edge indices.
        rev_order = np.argsort(dag_dst, kind="stable")
        rev_counts = np.bincount(dag_dst, minlength=num_scc).astype(np.int64)
        rev_indptr = np.zeros(num_scc + 1, dtype=np.int64)
        rev_indptr[1:] = np.cumsum(rev_counts)
        rev_pred = dag_src[rev_order].astype(np.int32, copy=False)
        rev_edge_index = rev_order.astype(np.int64, copy=False)
    else:
        dag_src = np.empty(0, dtype=np.int32)
        dag_dst = np.empty(0, dtype=np.int32)
        rep_u = np.empty(0, dtype=np.int32)
        rep_v = np.empty(0, dtype=np.int32)
        dag_indptr = np.zeros(num_scc + 1, dtype=np.int64)
        rev_indptr = np.zeros(num_scc + 1, dtype=np.int64)
        rev_pred = np.empty(0, dtype=np.int32)
        rev_edge_index = np.empty(0, dtype=np.int64)

    topo = topological_order(num_scc, dag_indptr, dag_dst)

    return {
        "n": int(n),
        "num_scc": int(num_scc),
        "labels": labels,
        "scc_sizes": scc_sizes,
        "vertex_order": vertex_order,
        "scc_offsets": scc_offsets,
        "dag_src": dag_src,
        "dag_dst": dag_dst,
        "dag_indptr": dag_indptr,
        "rep_u": rep_u,
        "rep_v": rep_v,
        "rev_indptr": rev_indptr,
        "rev_pred": rev_pred,
        "rev_edge_index": rev_edge_index,
        "topo": topo,
        "dag_edges": int(len(dag_dst)),
    }


def choose_scc_pivots(ctx, LF, LB, exact_forward, exact_backward):
    """
    Select one pivot per SCC.

    Following Section 4.6 of Borassi et al., prefer a vertex minimizing
    L_F(v)+L_B(v) among vertices whose forward/backward eccentricities are not
    both already known exactly. If an SCC has no such vertex, use the minimum
    score vertex in that SCC.
    """
    num_scc = ctx["num_scc"]
    order = ctx["vertex_order"]
    offsets = ctx["scc_offsets"]

    score = LF.astype(np.int64) + LB.astype(np.int64)
    unresolved = ~((exact_forward >= 0) & (exact_backward >= 0))

    pivots = np.empty(num_scc, dtype=np.int32)

    for c in range(num_scc):
        nodes = order[offsets[c]:offsets[c + 1]]
        candidate_nodes = nodes[unresolved[nodes]]

        if candidate_nodes.size == 0:
            candidate_nodes = nodes

        pivots[c] = int(candidate_nodes[np.argmin(score[candidate_nodes])])

    return pivots


def compute_pivot_internal_data(adj, adj_t, ctx, pivots):
    """Compute SCC-restricted distances to/from the selected pivots."""
    n = ctx["n"]
    num_scc = ctx["num_scc"]
    labels = ctx["labels"]
    sizes = ctx["scc_sizes"]

    dist_from_pivot = np.full(n, -1, dtype=np.int32)
    dist_to_pivot = np.full(n, -1, dtype=np.int32)
    ecc_forward_scc = np.zeros(num_scc, dtype=np.int64)
    ecc_backward_scc = np.zeros(num_scc, dtype=np.int64)

    queue = np.empty(n, dtype=np.int32)

    for c in range(num_scc):
        p = int(pivots[c])

        if sizes[c] == 1:
            dist_from_pivot[p] = 0
            dist_to_pivot[p] = 0
            continue

        ecc_forward_scc[c] = bfs_restricted_fill(
            adj.indptr,
            adj.indices,
            labels,
            c,
            p,
            dist_from_pivot,
            queue
        )

        ecc_backward_scc[c] = bfs_restricted_fill(
            adj_t.indptr,
            adj_t.indices,
            labels,
            c,
            p,
            dist_to_pivot,
            queue
        )

    return {
        "pivots": pivots,
        "dist_from_pivot": dist_from_pivot,
        "dist_to_pivot": dist_to_pivot,
        "ecc_forward_scc": ecc_forward_scc,
        "ecc_backward_scc": ecc_backward_scc,
    }


def scc_reachable(indptr, indices, num_scc, source_scc):
    """Reachable SCCs in a condensation DAG, including the source SCC."""
    reached = np.zeros(num_scc, dtype=bool)
    queue = np.empty(num_scc, dtype=np.int32)

    head = 0
    tail = 1
    queue[0] = source_scc
    reached[source_scc] = True

    while head < tail:
        c = int(queue[head])
        head += 1

        for pos in range(indptr[c], indptr[c + 1]):
            d = int(indices[pos])
            if not reached[d]:
                reached[d] = True
                queue[tail] = d
                tail += 1

    return reached


def compute_pivot_bounds_forward(ctx, pdata, vertex_UF, active=None):
    """Algorithm-3 forward pivot DP on the full or an induced SCC DAG."""
    num_scc = ctx["num_scc"]
    topo = ctx["topo"]
    dag_indptr = ctx["dag_indptr"]
    dag_dst = ctx["dag_dst"]
    rep_u = ctx["rep_u"]
    rep_v = ctx["rep_v"]

    pivots = pdata["pivots"]
    from_p = pdata["dist_from_pivot"]
    to_p = pdata["dist_to_pivot"]
    ecc_scc = pdata["ecc_forward_scc"]

    if active is None:
        active = np.ones(num_scc, dtype=bool)

    cap = vertex_UF[pivots].astype(np.int64, copy=False)
    out = np.zeros(num_scc, dtype=np.int64)

    for pos in range(num_scc - 1, -1, -1):
        c = int(topo[pos])
        if not active[c]:
            out[c] = 0
            continue

        value = int(ecc_scc[c])

        for e in range(dag_indptr[c], dag_indptr[c + 1]):
            d = int(dag_dst[e])
            if not active[d]:
                continue

            candidate = (
                int(from_p[rep_u[e]])
                + 1
                + int(to_p[rep_v[e]])
                + int(out[d])
            )
            if candidate > value:
                value = candidate

        out[c] = min(int(cap[c]), value)

    return out


def compute_pivot_bounds_backward(ctx, pdata, vertex_UB, active=None):
    """Algorithm-3 backward pivot DP on the full or an induced SCC DAG."""
    num_scc = ctx["num_scc"]
    topo = ctx["topo"]
    dag_src = ctx["dag_src"]
    rep_u = ctx["rep_u"]
    rep_v = ctx["rep_v"]
    rev_indptr = ctx["rev_indptr"]
    rev_edge_index = ctx["rev_edge_index"]

    pivots = pdata["pivots"]
    from_p = pdata["dist_from_pivot"]
    to_p = pdata["dist_to_pivot"]
    ecc_scc = pdata["ecc_backward_scc"]

    if active is None:
        active = np.ones(num_scc, dtype=bool)

    cap = vertex_UB[pivots].astype(np.int64, copy=False)
    out = np.zeros(num_scc, dtype=np.int64)

    for pos in range(num_scc):
        c = int(topo[pos])
        if not active[c]:
            out[c] = 0
            continue

        value = int(ecc_scc[c])

        for rp in range(rev_indptr[c], rev_indptr[c + 1]):
            e = int(rev_edge_index[rp])
            pred = int(dag_src[e])
            if not active[pred]:
                continue

            candidate = (
                int(to_p[rep_v[e]])
                + 1
                + int(from_p[rep_u[e]])
                + int(out[pred])
            )
            if candidate > value:
                value = candidate

        out[c] = min(int(cap[c]), value)

    return out


def apply_allcc_upper_bound(adj, adj_t, ctx, LF, LB,
                            exact_forward, exact_backward,
                            UF=None, UB=None):
    """Apply Borassi Algorithm 3 (AllCCUpperBound)."""
    n = ctx["n"]

    if UF is None:
        UF = np.full(n, n, dtype=np.int64)
    if UB is None:
        UB = np.full(n, n, dtype=np.int64)

    pivots = choose_scc_pivots(
        ctx, LF, LB, exact_forward, exact_backward
    )
    pdata = compute_pivot_internal_data(adj, adj_t, ctx, pivots)

    pivot_uf = compute_pivot_bounds_forward(ctx, pdata, UF)
    pivot_ub = compute_pivot_bounds_backward(ctx, pdata, UB)

    labels = ctx["labels"]
    new_uf = pdata["dist_to_pivot"].astype(np.int64) + pivot_uf[labels]
    new_ub = pdata["dist_from_pivot"].astype(np.int64) + pivot_ub[labels]

    UF = np.minimum(UF, new_uf)
    UB = np.minimum(UB, new_ub)

    known_f = exact_forward >= 0
    known_b = exact_backward >= 0
    UF[known_f] = exact_forward[known_f].astype(np.int64)
    UB[known_b] = exact_backward[known_b].astype(np.int64)

    return UF, UB, pdata


def single_cc_upper_bound(adj, adj_t, ctx, LF, LB,
                          exact_forward, exact_backward,
                          UF, UB, diameter_lb):
    """
    Apply a diameter-oriented implementation of SingleCCUpperBound.

    This follows Lemma 4.2 and Algorithm 4 of Borassi et al.:

      * select one pivot per SCC by minimizing L_F + L_B;
      * choose the main pivot q in the SCC containing the most diameter-open
        vertices;
      * perform exact forward/backward BFS from q;
      * compute AllCCUpperBound on the full SCC DAG;
      * compute the improved forward bound on the SCC subgraph obtained by
        removing SCCs reachable from q;
      * apply the symmetric backward construction by removing SCCs that can
        reach q;
      * propagate the improved pivot bounds to all vertices in each SCC.

    Returns updated bounds plus diagnostic information.
    """
    n = ctx["n"]
    labels = ctx["labels"]
    num_scc = ctx["num_scc"]

    pivots = choose_scc_pivots(
        ctx, LF, LB, exact_forward, exact_backward
    )

    open_f = UF > diameter_lb
    open_b = UB > diameter_lb
    if int(np.sum(open_f)) <= int(np.sum(open_b)):
        diameter_open = open_f
        active_family = "F"
    else:
        diameter_open = open_b
        active_family = "B"

    open_per_scc = np.bincount(
        labels[diameter_open],
        minlength=num_scc
    )
    main_scc = int(np.argmax(open_per_scc))
    q = int(pivots[main_scc])

    # Full forward/backward BFS from the main pivot q.
    dist_q_to, ecc_f_q, far_f_q = bfs_full(
        adj.indptr, adj.indices, n, q
    )
    dist_to_q, ecc_b_q, far_b_q = bfs_full(
        adj_t.indptr, adj_t.indices, n, q
    )

    exact_forward[q] = int(ecc_f_q)
    exact_backward[q] = int(ecc_b_q)

    # These BFSs also provide valid lower-bound updates (StepForward /
    # StepBackward information).
    finite_f = dist_q_to >= 0
    finite_b = dist_to_q >= 0
    LB[finite_f] = np.maximum(LB[finite_f], dist_q_to[finite_f])
    LF[finite_b] = np.maximum(LF[finite_b], dist_to_q[finite_b])

    new_diameter_lb = max(
        int(diameter_lb),
        int(ecc_f_q),
        int(ecc_b_q)
    )

    # Recompute pivots after the exact q values/lower bounds are incorporated,
    # but keep q as the pivot of the selected main SCC, as required by the
    # SingleCCUpperBound construction.
    pivots = choose_scc_pivots(
        ctx, LF, LB, exact_forward, exact_backward
    )
    pivots[main_scc] = q

    pdata = compute_pivot_internal_data(adj, adj_t, ctx, pivots)

    # Current exact values cap q immediately.
    UF[q] = min(int(UF[q]), int(ecc_f_q))
    UB[q] = min(int(UB[q]), int(ecc_b_q))

    # Algorithm 3 on the full SCC DAG.
    pivot_uf_full = compute_pivot_bounds_forward(ctx, pdata, UF)
    pivot_ub_full = compute_pivot_bounds_backward(ctx, pdata, UB)

    # SCCs reachable from q and SCCs that can reach q.
    reach_f = scc_reachable(
        ctx["dag_indptr"],
        ctx["dag_dst"],
        num_scc,
        main_scc
    )
    reach_b = scc_reachable(
        ctx["rev_indptr"],
        ctx["rev_pred"],
        num_scc,
        main_scc
    )

    # Forward Algorithm 4: G'_F removes ReachF(q).
    active_forward_subgraph = ~reach_f
    pivot_uf_sub = compute_pivot_bounds_forward(
        ctx, pdata, UF, active=active_forward_subgraph
    )

    pivot_uf = pivot_uf_full.copy()
    for c in np.flatnonzero(reach_b):
        c = int(c)
        p = int(pivots[c])

        if c == main_scc:
            improved = int(ecc_f_q)
        else:
            d_p_q = int(dist_to_q[p])
            # Because C can reach the main SCC, d(p,q) must be finite.
            through_q = d_p_q + int(ecc_f_q)
            outside_q = int(pivot_uf_sub[c])
            improved = max(through_q, outside_q)

        pivot_uf[c] = min(
            int(pivot_uf[c]),
            int(UF[p]),
            improved
        )

    # Symmetric backward Algorithm 4: remove ReachB(q), and improve pivots
    # reachable from q with d(q,p_i)+eB(q).
    active_backward_subgraph = ~reach_b
    pivot_ub_sub = compute_pivot_bounds_backward(
        ctx, pdata, UB, active=active_backward_subgraph
    )

    pivot_ub = pivot_ub_full.copy()
    for c in np.flatnonzero(reach_f):
        c = int(c)
        p = int(pivots[c])

        if c == main_scc:
            improved = int(ecc_b_q)
        else:
            d_q_p = int(dist_q_to[p])
            through_q = d_q_p + int(ecc_b_q)
            outside_q = int(pivot_ub_sub[c])
            improved = max(through_q, outside_q)

        pivot_ub[c] = min(
            int(pivot_ub[c]),
            int(UB[p]),
            improved
        )

    # Algorithm-3 propagation from SCC pivots to all vertices.
    new_uf = (
        pdata["dist_to_pivot"].astype(np.int64)
        + pivot_uf[labels]
    )
    new_ub = (
        pdata["dist_from_pivot"].astype(np.int64)
        + pivot_ub[labels]
    )

    UF[:] = np.minimum(UF, new_uf)
    UB[:] = np.minimum(UB, new_ub)

    known_f = exact_forward >= 0
    known_b = exact_backward >= 0
    UF[known_f] = exact_forward[known_f].astype(np.int64)
    UB[known_b] = exact_backward[known_b].astype(np.int64)

    info = {
        "main_pivot": q,
        "main_scc": main_scc,
        "main_scc_open": int(open_per_scc[main_scc]),
        "active_family": active_family,
        "ecc_f_q": int(ecc_f_q),
        "ecc_b_q": int(ecc_b_q),
        "far_f_q": int(far_f_q),
        "far_b_q": int(far_b_q),
    }

    return new_diameter_lb, UF, UB, info


# ---------------------------------------------------------------------------
# Exact diameter inside one weakly connected component
# ---------------------------------------------------------------------------

def exact_diameter_one_wcc(
    adj,
    num_sumsweep=4,
    singlecc_every=100,
    verbose=True
):
    """
    Exact diameter of one WCC using SumSweep, AllCCUpperBound,
    SingleCCUpperBound, and exact bound refinement.

    The scheduling is diameter-only and simpler than the original paper's
    joint radius/diameter expected-utility controller. SingleCCUpperBound is
    applied once initially and then periodically after `singlecc_every`
    paired exact refinements. Every stopping decision uses Borassi's rigorous
    diameter certificate D_L >= max U_F or D_L >= max U_B.
    """
    n = adj.shape[0]

    if n <= 1:
        return {
            "diameter": 0,
            "pair": (0, 0),
            "bfs_count": 0,
            "full_bfs_traversals": 0,
            "bfs_equivalent_cost": 0,
            "num_scc": n,
            "dag_edges": 0,
            "singlecc_calls": 0,
            "refinements": 0,
        }

    adj_t = adj.transpose().tocsr()

    (
        diameter_lb,
        LF,
        LB,
        exact_forward,
        exact_backward,
        best_pair,
    ) = sumsweep_lower_bound(
        adj,
        adj_t,
        num_sweeps=num_sumsweep
    )

    ctx = build_scc_context(adj)

    # ExactSumSweep initializes unknown upper bounds at |V|. Eccentricities
    # already computed during SumSweep are inserted as exact upper bounds.
    # AllCCUpperBound is not run as a separate technique here; it is invoked
    # internally by SingleCCUpperBound, matching the role described in the
    # paper more closely.
    UF = np.full(n, n, dtype=np.int64)
    UB = np.full(n, n, dtype=np.int64)
    known_f = exact_forward >= 0
    known_b = exact_backward >= 0
    UF[known_f] = exact_forward[known_f].astype(np.int64)
    UB[known_b] = exact_backward[known_b].astype(np.int64)

    if verbose:
        print(
            f"    SumSweep LB={diameter_lb}, "
            f"SCCs={ctx['num_scc']}, "
            f"SCC-DAG edges={ctx['dag_edges']}, "
            f"maxUF={int(np.max(UF))}, "
            f"maxUB={int(np.max(UB))}"
        )

    refinement = 0
    singlecc_calls = 0
    full_bfs_traversals = num_sumsweep
    bfs_equivalent_cost = num_sumsweep
    refinements_since_singlecc = singlecc_every

    while True:
        max_uf = int(np.max(UF))
        max_ub = int(np.max(UB))

        if diameter_lb >= max_uf or diameter_lb >= max_ub:
            break

        # Use SingleCCUpperBound before entering a long sequence of individual
        # refinements, and periodically thereafter. The original ExactSumSweep
        # chooses among techniques by expected utility; this diameter-only
        # implementation keeps the same bounding technique but uses a simpler
        # deterministic schedule.
        if singlecc_every > 0 and refinements_since_singlecc >= singlecc_every:
            before_open_f = int(np.sum(UF > diameter_lb))
            before_open_b = int(np.sum(UB > diameter_lb))
            before_small = min(before_open_f, before_open_b)
            before_dl = int(diameter_lb)

            diameter_lb, UF, UB, info = single_cc_upper_bound(
                adj,
                adj_t,
                ctx,
                LF,
                LB,
                exact_forward,
                exact_backward,
                UF,
                UB,
                diameter_lb
            )

            # SingleCCUpperBound performs two full BFSs from q. Following
            # Section 4.4 of Borassi et al., its total work (including SCC-
            # restricted searches and DAG processing) is reported as about
            # three BFS-equivalent units.
            full_bfs_traversals += 2
            bfs_equivalent_cost += 3
            singlecc_calls += 1
            refinements_since_singlecc = 0

            if info["ecc_f_q"] > before_dl and info["ecc_f_q"] >= info["ecc_b_q"]:
                best_pair = (info["main_pivot"], info["far_f_q"])
            elif info["ecc_b_q"] > before_dl:
                best_pair = (info["far_b_q"], info["main_pivot"])

            after_open_f = int(np.sum(UF > diameter_lb))
            after_open_b = int(np.sum(UB > diameter_lb))
            after_small = min(after_open_f, after_open_b)

            if verbose:
                print(
                    f"    SingleCC {singlecc_calls}: "
                    f"q={info['main_pivot']}, "
                    f"mainSCC={info['main_scc']}, "
                    f"openInSCC={info['main_scc_open']}, "
                    f"eF={info['ecc_f_q']}, eB={info['ecc_b_q']}, "
                    f"DL={diameter_lb}, "
                    f"maxUF={int(np.max(UF))}, "
                    f"maxUB={int(np.max(UB))}, "
                    f"openMin={before_small}->{after_small}"
                )

            continue

        refinement += 1
        refinements_since_singlecc += 1

        max_uf = int(np.max(UF))
        max_ub = int(np.max(UB))

        # Diameter-oriented StepForward / StepBackward selection. We work on
        # the upper-bound family closest to certification.
        if max_uf <= max_ub:
            source = int(np.argmax(UF))
        else:
            source = int(np.argmax(UB))

        dist_f, ecc_f, far_f = bfs_full(
            adj.indptr,
            adj.indices,
            n,
            source
        )
        dist_b, ecc_b, far_b = bfs_full(
            adj_t.indptr,
            adj_t.indices,
            n,
            source
        )
        full_bfs_traversals += 2
        bfs_equivalent_cost += 2

        exact_forward[source] = int(ecc_f)
        exact_backward[source] = int(ecc_b)

        if ecc_f > diameter_lb:
            diameter_lb = int(ecc_f)
            best_pair = (source, int(far_f))
        if ecc_b > diameter_lb:
            diameter_lb = int(ecc_b)
            best_pair = (int(far_b), source)

        UF[source] = int(ecc_f)
        UB[source] = int(ecc_b)

        # Same-SCC upper-bound propagation from the newly exact source.
        c = int(ctx["labels"][source])
        nodes_c = ctx["vertex_order"][
            ctx["scc_offsets"][c]:ctx["scc_offsets"][c + 1]
        ]

        UF[nodes_c] = np.minimum(
            UF[nodes_c],
            dist_b[nodes_c].astype(np.int64) + int(ecc_f)
        )
        UB[nodes_c] = np.minimum(
            UB[nodes_c],
            dist_f[nodes_c].astype(np.int64) + int(ecc_b)
        )

        finite_f = dist_f >= 0
        finite_b = dist_b >= 0
        LB[finite_f] = np.maximum(LB[finite_f], dist_f[finite_f])
        LF[finite_b] = np.maximum(LF[finite_b], dist_b[finite_b])

        if verbose and (
            refinement <= 10
            or refinement % 50 == 0
            or diameter_lb >= min(max_uf, max_ub)
        ):
            print(
                f"    refinement {refinement}: "
                f"source={source}, "
                f"eF={ecc_f}, eB={ecc_b}, "
                f"DL={diameter_lb}, "
                f"maxUF={int(np.max(UF))}, "
                f"maxUB={int(np.max(UB))}"
            )

    if verbose:
        print(
            f"    certified exact diameter = {diameter_lb}; "
            f"full BFS traversals={full_bfs_traversals}, "
            f"BFS-equivalent cost={bfs_equivalent_cost}, "
            f"SingleCC calls={singlecc_calls}, "
            f"paired refinements={refinement}"
        )

    return {
        "diameter": int(diameter_lb),
        "pair": (int(best_pair[0]), int(best_pair[1])),
        "bfs_count": int(bfs_equivalent_cost),
        "full_bfs_traversals": int(full_bfs_traversals),
        "bfs_equivalent_cost": int(bfs_equivalent_cost),
        "num_scc": int(ctx["num_scc"]),
        "dag_edges": int(ctx["dag_edges"]),
        "singlecc_calls": int(singlecc_calls),
        "refinements": int(refinement),
    }


# ---------------------------------------------------------------------------
# Full input graph: apply exact solver to all relevant WCCs
# ---------------------------------------------------------------------------

def load_graph(file_path):
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["src", "dst"],
        comment="#"
    )

    original_ids = np.unique(
        df[["src", "dst"]].to_numpy().ravel()
    )

    mapping = {
        node_id: i
        for i, node_id in enumerate(original_ids)
    }

    src = df["src"].map(mapping).to_numpy(dtype=np.int32)
    dst = df["dst"].map(mapping).to_numpy(dtype=np.int32)

    adj = csr_matrix(
        (
            np.ones(len(src), dtype=np.uint8),
            (src, dst)
        ),
        shape=(len(original_ids), len(original_ids))
    )

    adj.sum_duplicates()
    adj.data[:] = 1
    adj.eliminate_zeros()
    adj.sort_indices()

    return adj, original_ids, len(df)


def run_web_stanford_demo(
    file_path,
    num_sumsweep=4,
    singlecc_every=100,
    output_csv="borassi_wcc_results_singlecc.csv"
):
    start = time.time()

    adj, original_ids, raw_edge_rows = load_graph(file_path)
    n = adj.shape[0]
    m = int(adj.nnz)

    num_wcc, wcc_labels = connected_components(
        adj,
        directed=True,
        connection="weak",
        return_labels=True
    )
    wcc_labels = wcc_labels.astype(np.int32, copy=False)

    wcc_sizes = np.bincount(
        wcc_labels,
        minlength=num_wcc
    ).astype(np.int64)

    component_order = np.argsort(-wcc_sizes)

    node_order = np.argsort(wcc_labels, kind="stable")
    offsets = np.zeros(num_wcc + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(wcc_sizes)

    print("=" * 88)
    print("BORASSI-STYLE FULL-GRAPH DIRECTED DIAMETER")
    print("=" * 88)
    print(f"Input file                 : {os.path.basename(file_path)}")
    print(f"Nodes                      : {n}")
    print(f"Raw input edge rows        : {raw_edge_rows}")
    print(f"Unique directed edges      : {m}")
    print(f"Weakly connected components: {num_wcc}")
    print(f"Largest WCC size           : {int(wcc_sizes[component_order[0]])}")
    print()

    global_diameter = -1
    global_pair_original = None
    winning_component = None
    results = []

    # Process WCCs from largest to smallest. Once a global lower bound D is
    # known, any WCC with |W|-1 <= D cannot possibly improve it.
    for rank, comp in enumerate(component_order, start=1):
        comp = int(comp)
        size = int(wcc_sizes[comp])

        if global_diameter >= 0 and size - 1 <= global_diameter:
            results.append({
                "WCC rank by size": rank,
                "WCC label": comp,
                "Nodes": size,
                "Unique directed edges": None,
                "Processed": False,
                "Skip reason": f"|W|-1 <= current global D ({global_diameter})",
                "Exact WCC diameter": None,
                "Full BFS traversals": 0,
                "BFS-equivalent cost": 0,
                "SCC count": None,
                "SCC DAG edges": None,
                "Diameter source original ID": None,
                "Diameter target original ID": None,
            })
            continue

        nodes = node_order[offsets[comp]:offsets[comp + 1]]

        sub_adj = (
            adj[nodes, :][:, nodes]
            .tocsr()
        )
        sub_adj.sum_duplicates()
        sub_adj.eliminate_zeros()
        sub_adj.sort_indices()

        sub_m = int(sub_adj.nnz)

        print(
            f"[WCC rank {rank}] "
            f"nodes={size:,}, edges={sub_m:,}, "
            f"current global D={global_diameter}"
        )

        res = exact_diameter_one_wcc(
            sub_adj,
            num_sumsweep=num_sumsweep,
            singlecc_every=singlecc_every,
            verbose=True
        )

        d = int(res["diameter"])
        src_local, dst_local = res["pair"]

        src_full = int(nodes[src_local])
        dst_full = int(nodes[dst_local])

        src_original = original_ids[src_full]
        dst_original = original_ids[dst_full]

        if d > global_diameter:
            global_diameter = d
            global_pair_original = (
                src_original,
                dst_original
            )
            winning_component = comp

            print(
                f"  >>> NEW GLOBAL DIAMETER = {global_diameter} "
                f"(original node IDs: {src_original} -> {dst_original})"
            )

        results.append({
            "WCC rank by size": rank,
            "WCC label": comp,
            "Nodes": size,
            "Unique directed edges": sub_m,
            "Processed": True,
            "Skip reason": "",
            "Exact WCC diameter": d,
            "Full BFS traversals": int(res["full_bfs_traversals"]),
            "BFS-equivalent cost": int(res["bfs_equivalent_cost"]),
            "SCC count": int(res["num_scc"]),
            "SCC DAG edges": int(res["dag_edges"]),
            "SingleCC calls": int(res["singlecc_calls"]),
            "Paired refinements": int(res["refinements"]),
            "Diameter source original ID": src_original,
            "Diameter target original ID": dst_original,
        })

        print()

    elapsed = (time.time() - start) / 60.0

    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False)

    largest_comp = int(component_order[0])
    largest_rows = result_df[
        result_df["WCC label"] == largest_comp
    ]

    largest_wcc_diameter = None
    if not largest_rows.empty:
        value = largest_rows.iloc[0]["Exact WCC diameter"]
        if pd.notna(value):
            largest_wcc_diameter = int(value)

    print("=" * 88)
    print("FINAL RESULT")
    print("=" * 88)
    print(f"Largest-WCC exact diameter : {largest_wcc_diameter}")
    print(f"Complete-graph exact diameter: {global_diameter}")
    print(f"Winning WCC label          : {winning_component}")
    print(f"Diametral pair             : {global_pair_original}")
    print(f"Total time                 : {elapsed:.2f} min")
    print(f"WCC details saved to       : {os.path.abspath(output_csv)}")
    print("=" * 88)

    return global_diameter, result_df


def self_test():
    """
    Small deterministic correctness test against exhaustive BFS.
    """
    edges = np.array([
        [0, 1],
        [1, 2],
        [2, 0],
        [2, 3],
        [10, 11],
        [11, 12],
        [12, 13],
        [13, 14],
        [14, 15],
    ], dtype=np.int32)

    nodes = np.unique(edges)
    mapping = {v: i for i, v in enumerate(nodes)}
    src = np.array([mapping[x] for x in edges[:, 0]], dtype=np.int32)
    dst = np.array([mapping[x] for x in edges[:, 1]], dtype=np.int32)

    adj = csr_matrix(
        (
            np.ones(len(src), dtype=np.uint8),
            (src, dst)
        ),
        shape=(len(nodes), len(nodes))
    )

    num_wcc, labels = connected_components(
        adj,
        directed=True,
        connection="weak",
        return_labels=True
    )

    exact = 0
    for c in range(num_wcc):
        idx = np.flatnonzero(labels == c)
        sub = adj[idx, :][:, idx].tocsr()

        # Exhaustive reference.
        brute = 0
        for s in range(sub.shape[0]):
            _, ecc, _ = bfs_full(
                sub.indptr,
                sub.indices,
                sub.shape[0],
                s
            )
            brute = max(brute, int(ecc))

        test = exact_diameter_one_wcc(
            sub,
            num_sumsweep=4,
            singlecc_every=2,
            verbose=False
        )["diameter"]

        if brute != test:
            raise AssertionError(
                f"Self-test failed in WCC {c}: brute={brute}, method={test}"
            )

        exact = max(exact, test)

    print(f"Self-test passed. Complete-graph diameter = {exact}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute the complete-input finite-distance directed diameter by "
            "applying a Borassi-style exact solver to all relevant WCCs."
        )
    )

    parser.add_argument(
        "file",
        nargs="?",
        default="web-Stanford.txt",
        help="Whitespace-separated directed edge-list file."
    )

    parser.add_argument(
        "--sweeps",
        type=int,
        default=4,
        help="Number of initial SumSweep-style BFS traversals (default: 4)."
    )


    parser.add_argument(
        "--singlecc-every",
        type=int,
        default=100,
        help=(
            "Apply SingleCCUpperBound initially and after this many paired "
            "exact refinements (default: 100; use 0 to disable)."
        )
    )

    parser.add_argument(
        "--output",
        default="borassi_wcc_results_singlecc.csv",
        help="CSV file for per-WCC results."
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a small built-in correctness test and exit."
    )

    args = parser.parse_args()

    # Compile the two Numba BFS kernels before timing the real graph.
    tiny_indptr = np.array([0, 1, 2, 2], dtype=np.int32)
    tiny_indices = np.array([1, 2], dtype=np.int32)
    bfs_full(tiny_indptr, tiny_indices, 3, 0)

    tiny_labels = np.zeros(3, dtype=np.int32)
    tiny_out = np.full(3, -1, dtype=np.int32)
    tiny_queue = np.empty(3, dtype=np.int32)
    bfs_restricted_fill(
        tiny_indptr,
        tiny_indices,
        tiny_labels,
        0,
        0,
        tiny_out,
        tiny_queue
    )

    if args.self_test:
        self_test()
    else:
        if not os.path.exists(args.file):
            raise FileNotFoundError(
                f"Input file not found: {args.file}"
            )

        run_web_stanford_demo(
            args.file,
            num_sumsweep=args.sweeps,
            singlecc_every=args.singlecc_every,
            output_csv=args.output
        )
