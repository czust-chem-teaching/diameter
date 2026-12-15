import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from multiprocessing import Pool, freeze_support, cpu_count

import time
import os
import argparse
import hashlib

from numba import njit


# ============================================================
# Globals
# ============================================================

_GLOBAL_INDPTR = None
_GLOBAL_INDICES = None
_GLOBAL_INDPTR_T = None
_GLOBAL_INDICES_T = None
_NUM_NODES = 0

# Reusable Stage-2 workspace (one copy per worker process).
# This avoids allocating/initializing an O(n) visited array for every node.
_GLOBAL_RS_VISITED = None
_GLOBAL_RS_QUEUE = None
_GLOBAL_RS_TOKEN = 0

# RCC bounds are exact integer quantities.  Use an integer sentinel for +infinity
# rather than float32 so that pruning can never be affected by rounding.
RCC_INF = np.iinfo(np.int64).max // 4

# Exact diameters established in the main benchmark experiment.
# These values are used only for sensitivity-study consistency checks;
# they do not participate in any pruning or diameter computation.
KNOWN_EXACT_DIAMETERS = {
    "web-notredame.txt": 93,
    "web-stanford.txt": 753,
    "web-google.txt": 51,
    "twitter.txt": 15,
    "livejournal.txt": 22,
    "pokec.txt": 18,
    "gplus.txt": 13,
    "wikitalk.txt": 11,
}

DEFAULT_NETWORK_FILES = [
    "web-Google.txt",
    "pokec.txt",
    "web-NotreDame.txt",
    "web-Stanford.txt",
    "WikiTalk.txt",
    "twitter.txt",
    "gplus.txt",
    "livejournal.txt",
]

DEFAULT_SENSITIVITY_NETWORKS = [
    "web-Stanford.txt",
    "web-Google.txt",
    "pokec.txt",
    "WikiTalk.txt",
]

DEFAULT_SENSITIVITY_Q = [100, 250, 500, 1000]
DEFAULT_SENSITIVITY_SEEDS = [2022, 2023, 2024, 2025, 2026]

DEFAULT_THRESHOLD_Q = 500
DEFAULT_THRESHOLD_SEEDS = [2022, 2023, 2024, 2025, 2026]
DEFAULT_THRESHOLD_K_VALUES = [1, 2]


def init_worker(
    indptr,
    indices,
    indptr_t,
    indices_t,
    num_nodes
):
    global _GLOBAL_INDPTR
    global _GLOBAL_INDICES
    global _GLOBAL_INDPTR_T
    global _GLOBAL_INDICES_T
    global _NUM_NODES
    global _GLOBAL_RS_VISITED
    global _GLOBAL_RS_QUEUE
    global _GLOBAL_RS_TOKEN

    _GLOBAL_INDPTR = indptr
    _GLOBAL_INDICES = indices

    _GLOBAL_INDPTR_T = indptr_t
    _GLOBAL_INDICES_T = indices_t

    _NUM_NODES = num_nodes

    # Stage-2 arrays are allocated lazily, only in workers that actually
    # execute local-expansion tasks.
    _GLOBAL_RS_VISITED = None
    _GLOBAL_RS_QUEUE = None
    _GLOBAL_RS_TOKEN = 0


# ============================================================
# Fast directed BFS
# ============================================================

@njit(fastmath=True)
def numba_fast_bfs(
    indptr,
    indices,
    num_nodes,
    source_node
):
    """
    Exact directed BFS.

    dists[v] = shortest directed distance source -> v
    dists[v] = -1 if v is unreachable.

    Returns
    -------
    dists
    sum_dists
        Sum of all finite distances excluding the source.
    reachable_count
        Number of reachable nodes excluding source.
    max_ecc
        Reachable eccentricity of source.
    """

    dists = np.full(
        num_nodes,
        -1,
        dtype=np.int32
    )

    queue = np.empty(
        num_nodes,
        dtype=np.int32
    )

    head = 0
    tail = 0

    queue[tail] = source_node
    tail += 1

    dists[source_node] = 0

    max_ecc = 0
    reachable_count = 0
    sum_dists = np.int64(0)

    while head < tail:

        curr = queue[head]
        head += 1

        curr_d = dists[curr]

        start_idx = indptr[curr]
        end_idx = indptr[curr + 1]

        for p in range(
            start_idx,
            end_idx
        ):

            nb = indices[p]

            if dists[nb] == -1:

                d = curr_d + 1

                dists[nb] = d

                queue[tail] = nb
                tail += 1

                sum_dists += np.int64(d)
                reachable_count += 1

                if d > max_ecc:
                    max_ecc = d

    return (
        dists,
        sum_dists,
        reachable_count,
        max_ecc
    )


# ============================================================
# RS_k
# ============================================================

@njit(fastmath=True)
def numba_calc_rs_k(
    indptr,
    indices,
    node_idx,
    k,
    visited_marker,
    queue,
    visit_token
):
    """
    RS_k(u): number of nodes reached within k directed BFS layers.

    The caller supplies a reusable visited-marker array and queue.  A unique
    integer visit_token identifies the current BFS, so the function touches
    only nodes/edges actually explored and does not initialize an O(n) array
    for every source node.

    still_growing=False means the BFS frontier was exhausted before depth k,
    hence epsilon(u) < k.
    """

    head = 0
    tail = 0

    queue[tail] = node_idx
    tail += 1
    visited_marker[node_idx] = visit_token

    layer_end = tail
    current_step = 0
    still_growing = True

    while (
        head < tail
        and
        current_step < k
    ):

        curr = queue[head]
        head += 1

        start_idx = indptr[curr]
        end_idx = indptr[curr + 1]

        for p in range(
            start_idx,
            end_idx
        ):

            nb = indices[p]

            if visited_marker[nb] != visit_token:

                visited_marker[nb] = visit_token

                queue[tail] = nb
                tail += 1

        if head == layer_end:

            if tail == layer_end:

                still_growing = False
                break

            layer_end = tail
            current_step += 1

    return tail, still_growing


# ============================================================
# SCC-DAG forward closure Q_s
# ============================================================

@njit
def scc_forward_closure(
    dag_indptr,
    dag_indices,
    num_scc,
    source_scc
):
    """
    Q_s = SCCs reachable from sentinel SCC,
    including the sentinel SCC itself.
    """

    reachable = np.zeros(
        num_scc,
        dtype=np.uint8
    )

    queue = np.empty(
        num_scc,
        dtype=np.int32
    )

    head = 0
    tail = 0

    reachable[source_scc] = 1

    queue[tail] = source_scc
    tail += 1

    while head < tail:

        c = queue[head]
        head += 1

        for p in range(
            dag_indptr[c],
            dag_indptr[c + 1]
        ):

            d = dag_indices[p]

            if reachable[d] == 0:

                reachable[d] = 1

                queue[tail] = d
                tail += 1

    return reachable


# ============================================================
# Rigorous SCC escape bound
# ============================================================

@njit
def compute_escape_bound(
    dag_indptr,
    dag_indices,
    topo_order,
    scc_sizes,
    in_Q
):
    """
    For SCC C outside Q_s:

        E_s(C)
        =
        (|C|-1)
        +
        max(
            0,
            max_{C->D, D outside Q_s}
            [1 + E_s(D)]
        )

    This is a rigorous upper bound on distances to targets
    reachable from C but lying outside the sentinel's
    reachable SCC closure Q_s.
    """

    num_scc = len(
        scc_sizes
    )

    E = np.zeros(
        num_scc,
        dtype=np.int64
    )

    for pos in range(
        len(topo_order) - 1,
        -1,
        -1
    ):

        c = topo_order[pos]

        if in_Q[c] == 1:

            E[c] = 0
            continue

        best = np.int64(0)

        for p in range(
            dag_indptr[c],
            dag_indptr[c + 1]
        ):

            d = dag_indices[p]

            # Once the path enters Q_s,
            # the sentinel triangle bound takes over.
            if in_Q[d] == 1:
                continue

            val = (
                np.int64(1)
                +
                E[d]
            )

            if val > best:
                best = val

        E[c] = (
            np.int64(
                scc_sizes[c] - 1
            )
            +
            best
        )

    return E


# ============================================================
# Workers
# ============================================================

def worker_sssp_directed(
    node_idx
):
    """
    Each sampled node serves as a sentinel.

    No reachability-based sampling threshold is imposed.
    """

    global _GLOBAL_INDPTR
    global _GLOBAL_INDICES
    global _GLOBAL_INDPTR_T
    global _GLOBAL_INDICES_T
    global _NUM_NODES

    # --------------------------------------------------------
    # Forward exact BFS
    # --------------------------------------------------------

    (
        _,
        ssspl,
        ssspn,
        ecc_out_v
    ) = numba_fast_bfs(
        _GLOBAL_INDPTR,
        _GLOBAL_INDICES,
        _NUM_NODES,
        node_idx
    )

    # --------------------------------------------------------
    # Reverse BFS
    #
    # On transpose:
    # d_to_s[u] = d_G(u, sentinel)
    # --------------------------------------------------------

    (
        d_to_s,
        _,
        _,
        _
    ) = numba_fast_bfs(
        _GLOBAL_INDPTR_T,
        _GLOBAL_INDICES_T,
        _NUM_NODES,
        node_idx
    )

    # Keep exact integer distances.  -1 denotes unreachable.
    # Do not convert these certificate inputs to float32.
    return (
        node_idx,
        ssspl,
        ssspn,
        ecc_out_v,
        d_to_s
    )


def worker_calc_rs(
    args
):
    node_idx, k = args

    global _GLOBAL_INDPTR
    global _GLOBAL_INDICES
    global _NUM_NODES
    global _GLOBAL_RS_VISITED
    global _GLOBAL_RS_QUEUE
    global _GLOBAL_RS_TOKEN

    # Allocate O(n) workspace only once per Stage-2 worker process.
    if _GLOBAL_RS_VISITED is None:
        _GLOBAL_RS_VISITED = np.zeros(
            _NUM_NODES,
            dtype=np.int32
        )
        _GLOBAL_RS_QUEUE = np.empty(
            _NUM_NODES,
            dtype=np.int32
        )
        _GLOBAL_RS_TOKEN = 1
    else:
        _GLOBAL_RS_TOKEN += 1

        # Defensive overflow handling.  In the present experiments each worker
        # processes far fewer than 2^31 local BFS tasks, so this branch should
        # never be reached, but it keeps the marker scheme exact in general.
        if _GLOBAL_RS_TOKEN >= np.iinfo(np.int32).max:
            _GLOBAL_RS_VISITED.fill(0)
            _GLOBAL_RS_TOKEN = 1

    rs_val, still_growing = (
        numba_calc_rs_k(
            _GLOBAL_INDPTR,
            _GLOBAL_INDICES,
            node_idx,
            k,
            _GLOBAL_RS_VISITED,
            _GLOBAL_RS_QUEUE,
            np.int32(_GLOBAL_RS_TOKEN)
        )
    )

    return (
        node_idx,
        rs_val,
        bool(still_growing)
    )


def worker_final_check(
    cand_idx
):
    global _GLOBAL_INDPTR
    global _GLOBAL_INDICES
    global _NUM_NODES

    (
        _,
        _,
        _,
        ecc
    ) = numba_fast_bfs(
        _GLOBAL_INDPTR,
        _GLOBAL_INDICES,
        _NUM_NODES,
        cand_idx
    )

    return (
        cand_idx,
        ecc
    )


# ============================================================
# Build SCC condensation DAG
# ============================================================

def build_condensation_dag(
    adj,
    scc_labels,
    num_scc
):
    num_nodes = adj.shape[0]

    src_nodes = np.repeat(
        np.arange(
            num_nodes,
            dtype=np.int32
        ),
        np.diff(
            adj.indptr
        )
    )

    dst_nodes = (
        adj.indices
        .astype(
            np.int32,
            copy=False
        )
    )

    src_scc = (
        scc_labels[
            src_nodes
        ]
    )

    dst_scc = (
        scc_labels[
            dst_nodes
        ]
    )

    mask = (
        src_scc
        !=
        dst_scc
    )

    dag_src = (
        src_scc[
            mask
        ]
    )

    dag_dst = (
        dst_scc[
            mask
        ]
    )

    dag = csr_matrix(
        (
            np.ones(
                len(dag_src),
                dtype=np.uint8
            ),
            (
                dag_src,
                dag_dst
            )
        ),
        shape=(
            num_scc,
            num_scc
        )
    )

    dag.sum_duplicates()

    dag.data[:] = 1

    dag.eliminate_zeros()

    del src_nodes
    del src_scc
    del dst_scc
    del mask
    del dag_src
    del dag_dst

    return dag


# ============================================================
# Topological ordering of SCC-DAG
# ============================================================

def topological_order(
    dag
):
    num_scc = (
        dag.shape[0]
    )

    indegree = np.asarray(
        dag.sum(axis=0)
    ).ravel().astype(
        np.int64
    )

    queue = np.empty(
        num_scc,
        dtype=np.int32
    )

    topo = np.empty(
        num_scc,
        dtype=np.int32
    )

    head = 0
    tail = 0

    for c in range(
        num_scc
    ):

        if indegree[c] == 0:

            queue[tail] = c
            tail += 1

    count = 0

    while head < tail:

        c = queue[head]
        head += 1

        topo[count] = c
        count += 1

        for p in range(
            dag.indptr[c],
            dag.indptr[c + 1]
        ):

            d = dag.indices[p]

            indegree[d] -= 1

            if indegree[d] == 0:

                queue[tail] = d
                tail += 1

    if count != num_scc:

        raise RuntimeError(
            "Condensation graph is not a DAG."
        )

    return topo


# ============================================================
# Run one network
# ============================================================

def run_single_network(
    file_name,
    largest_wcc_only=False,
    target_samples=500,
    random_seed=2026,
    max_workers_limit=14,
    forced_k=None
):
    file_path = os.path.join(
        ".",
        file_name
    )

    if not os.path.exists(
        file_path
    ):

        print(
            f"[Error] File not found: "
            f"{file_path}"
        )

        return None

    if target_samples < 1:
        raise ValueError("target_samples must be >= 1")

    if max_workers_limit < 1:
        raise ValueError("max_workers_limit must be >= 1")

    if forced_k is not None and int(forced_k) < 1:
        raise ValueError("forced_k must be >= 1 when specified")

    total_start = time.time()

    print(
        "\n"
        +
        "=" * 80
    )

    run_label = (
        f"{file_name} [largest WCC]"
        if largest_wcc_only
        else file_name
    )

    print(
        f"RCC EXACT DIAMETER: "
        f"{run_label}"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # Load graph
    # ========================================================

    df = pd.read_csv(
        file_path,
        sep=r'\s+',
        header=None,
        names=[
            "src",
            "dst"
        ],
        comment="#"
    )

    unique_nodes = np.unique(
        df[
            [
                "src",
                "dst"
            ]
        ].values
    )

    full_num_nodes = len(
        unique_nodes
    )

    raw_edge_rows = len(
        df
    )

    mapping = {
        node: i
        for i, node
        in enumerate(
            unique_nodes
        )
    }

    src_idx = (
        df["src"]
        .map(mapping)
        .to_numpy()
    )

    dst_idx = (
        df["dst"]
        .map(mapping)
        .to_numpy()
    )

    adj = csr_matrix(
        (
            np.ones(
                raw_edge_rows,
                dtype=bool
            ),
            (
                src_idx,
                dst_idx
            )
        ),
        shape=(
            full_num_nodes,
            full_num_nodes
        )
    )

    # The algorithm runs on the deduplicated CSR graph, so M must be adj.nnz,
    # not the number of raw rows in the input file.
    adj.sum_duplicates()
    adj.eliminate_zeros()

    full_unique_edges = int(
        adj.nnz
    )

    graph_scope = "Full graph"
    weak_component_count = None
    largest_wcc_full_size = None

    if largest_wcc_only:

        (
            weak_component_count,
            weak_labels
        ) = connected_components(
            adj,
            directed=True,
            connection="weak",
            return_labels=True
        )

        weak_sizes = np.bincount(
            weak_labels,
            minlength=weak_component_count
        )

        largest_wcc_label = int(
            np.argmax(
                weak_sizes
            )
        )

        largest_wcc_nodes = np.flatnonzero(
            weak_labels == largest_wcc_label
        )

        largest_wcc_full_size = int(
            largest_wcc_nodes.size
        )

        adj = (
            adj[
                largest_wcc_nodes,
                :
            ][
                :,
                largest_wcc_nodes
            ]
            .tocsr()
        )

        # Preserve canonical CSR form after subgraph extraction.
        adj.sum_duplicates()
        adj.eliminate_zeros()

        graph_scope = "Largest WCC"

        del weak_labels
        del weak_sizes
        del largest_wcc_nodes

    num_nodes = int(
        adj.shape[0]
    )

    # Effective number of directed edges actually processed by the algorithm.
    num_edges = int(
        adj.nnz
    )

    adj_t = (
        adj
        .transpose()
        .tocsr()
    )

    print(
        f"Scope = {graph_scope}"
    )

    if largest_wcc_only:
        print(
            f"Original graph nodes = {full_num_nodes}"
        )
        print(
            f"Original unique directed edges = {full_unique_edges}"
        )
        print(
            f"Weakly connected components = {weak_component_count}"
        )
        print(
            f"Largest WCC nodes = {largest_wcc_full_size}"
        )
    else:
        print(
            f"Raw input edge rows = {raw_edge_rows}"
        )

    print(
        f"Nodes = {num_nodes}"
    )

    print(
        f"Unique directed edges processed = {num_edges}"
    )

    # ========================================================
    # SCC decomposition
    # ========================================================

    scc_start = time.time()

    (
        num_scc,
        scc_labels
    ) = connected_components(
        adj,
        directed=True,
        connection="strong",
        return_labels=True
    )

    scc_labels = (
        scc_labels.astype(
            np.int32,
            copy=False
        )
    )

    scc_sizes = np.bincount(
        scc_labels,
        minlength=num_scc
    ).astype(
        np.int32
    )

    largest_scc = int(
        np.max(
            scc_sizes
        )
    )

    print(
        f"SCC count = "
        f"{num_scc}"
    )

    print(
        f"Largest SCC = "
        f"{largest_scc} "
        f"("
        f"{largest_scc / num_nodes * 100:.2f}%"
        f")"
    )

    # ========================================================
    # Condensation DAG
    # ========================================================

    dag = (
        build_condensation_dag(
            adj,
            scc_labels,
            num_scc
        )
    )

    topo = (
        topological_order(
            dag
        )
    )

    print(
        f"SCC DAG edges = "
        f"{dag.nnz}"
    )

    print(
        f"SCC preprocessing = "
        f"{time.time() - scc_start:.2f} sec"
    )

    # ========================================================
    # CSR arrays
    # ========================================================

    indptr = (
        adj.indptr
        .astype(
            np.int32
        )
    )

    indices = (
        adj.indices
        .astype(
            np.int32
        )
    )

    indptr_t = (
        adj_t.indptr
        .astype(
            np.int32
        )
    )

    indices_t = (
        adj_t.indices
        .astype(
            np.int32
        )
    )

    dag_indptr = (
        dag.indptr
        .astype(
            np.int32
        )
    )

    dag_indices = (
        dag.indices
        .astype(
            np.int32
        )
    )

    # ========================================================
    # Numba warm-up
    # ========================================================

    numba_fast_bfs(
        indptr,
        indices,
        num_nodes,
        0
    )

    warm_rs_visited = np.zeros(
        num_nodes,
        dtype=np.int32
    )
    warm_rs_queue = np.empty(
        num_nodes,
        dtype=np.int32
    )

    numba_calc_rs_k(
        indptr,
        indices,
        0,
        1,
        warm_rs_visited,
        warm_rs_queue,
        np.int32(1)
    )

    del warm_rs_visited
    del warm_rs_queue

    dummy_Q = (
        scc_forward_closure(
            dag_indptr,
            dag_indices,
            num_scc,
            0
        )
    )

    compute_escape_bound(
        dag_indptr,
        dag_indices,
        topo,
        scc_sizes,
        dummy_Q
    )

    max_workers = min(
        cpu_count(),
        int(max_workers_limit)
    )

    # ========================================================
    # Stage 1: sentinel calibration and RCC construction
    # ========================================================

    actual_target_samples = min(
        int(target_samples),
        num_nodes
    )

    print(
        "\nStage 1: "
        f"{actual_target_samples}-node scale calibration + RCC construction"
    )
    print(
        f"Sampling seed = {int(random_seed)}"
    )

    # Parameterized random seed for reproducible sensitivity experiments.
    rng = np.random.default_rng(int(random_seed))
    sample_indices = rng.choice(
        num_nodes,
        actual_target_samples,
        replace=False
    )

    # Deterministic fingerprint used by paired k-threshold experiments to
    # verify that two runs use exactly the same sentinel sample.  Sorting
    # makes the fingerprint independent of the order returned by rng.choice.
    sample_fingerprint = hashlib.sha256(
        np.sort(sample_indices.astype(np.int64, copy=False)).tobytes()
    ).hexdigest()[:16]

    print(
        f"Sample fingerprint = {sample_fingerprint}"
    )

    with Pool(
        processes=max_workers,
        initializer=init_worker,
        initargs=(
            indptr,
            indices,
            indptr_t,
            indices_t,
            num_nodes
        )
    ) as pool:

        results = pool.map(
            worker_sssp_directed,
            sample_indices
        )

    # ========================================================
    # All sampled nodes contribute to scale calibration,
    # lower-bound construction, and RCC construction.
    # ========================================================

    sum_ssspl = 0.0
    sum_ssspn = 0.0

    initial_lb = 0

    # Rigorous RCC UB.  Exact integer storage prevents floating-point
    # roundoff from ever affecting a pruning decision.
    rcc_ub = np.full(
        num_nodes,
        RCC_INF,
        dtype=np.int64
    )

    same_scc_ever = np.zeros(
        num_nodes,
        dtype=bool
    )

    escape_rcc_ever = np.zeros(
        num_nodes,
        dtype=bool
    )

    sample_count = len(
        results
    )

    samples_with_reachability = 0

    certificate_start = time.time()

    for (
        sentinel,
        ssspl,
        ssspn,
        ecc_s,
        d_to_s
    ) in results:

        # ====================================================
        # 1. Characteristic-scale estimation
        #
        # Use all sampled finite non-self distances.
        # numba_fast_bfs returns ssspn excluding the source itself.
        # ====================================================

        if ssspn > 0:

            sum_ssspl += float(
                ssspl
            )

            sum_ssspn += float(
                ssspn
            )

            samples_with_reachability += 1

        # ====================================================
        # 2. Initial diameter lower bound
        #
        # Use all sampled exact eccentricities.
        # ====================================================

        if ecc_s > initial_lb:

            initial_lb = (
                ecc_s
            )

        # ====================================================
        # 3. RCC construction
        #
        # Every sampled node may act as a sentinel. A sentinel
        # contributes a finite upper bound only when the RCC
        # conditions are satisfied.
        # ====================================================

        Cs = (
            scc_labels[
                sentinel
            ]
        )

        # ----------------------------------------------------
        # Q_s
        # ----------------------------------------------------

        in_Q = (
            scc_forward_closure(
                dag_indptr,
                dag_indices,
                num_scc,
                Cs
            )
        )

        # ----------------------------------------------------
        # Escape bound E_s
        # ----------------------------------------------------

        escape_scc = (
            compute_escape_bound(
                dag_indptr,
                dag_indices,
                topo,
                scc_sizes,
                in_Q
            )
        )

        # ----------------------------------------------------
        # Sentinel score
        # ----------------------------------------------------

        finite = (
            d_to_s
            >=
            0
        )

        # Exact integer certificate value B_s(u) = d(u,s) + epsilon(s).
        # Entries with d_to_s == -1 are masked out by `finite` below.
        score = d_to_s.astype(
            np.int64,
            copy=True
        )
        score[finite] += np.int64(
            ecc_s
        )

        node_scc = (
            scc_labels
        )

        same = (
            node_scc
            ==
            Cs
        )

        outside_Q = (
            in_Q[
                node_scc
            ]
            ==
            0
        )

        escape_node = (
            escape_scc[
                node_scc
            ]
        )

        # ----------------------------------------------------
        # Same-SCC certificate
        # ----------------------------------------------------

        safe_same = (
            finite
            &
            same
        )

        # ----------------------------------------------------
        # SCC-DAG escape certificate
        # ----------------------------------------------------

        safe_escape = (
            finite
            &
            (~same)
            &
            outside_Q
            &
            (
                escape_node
                <=
                score
            )
        )

        safe = (
            safe_same
            |
            safe_escape
        )

        rcc_ub[
            safe
        ] = np.minimum(
            rcc_ub[
                safe
            ],
            score[
                safe
            ]
        )

        same_scc_ever[
            safe_same
        ] = True

        escape_rcc_ever[
            safe_escape
        ] = True

    del results

    cert_time = (
        time.time()
        -
        certificate_start
    )

    # ========================================================
    # Characteristic finite-distance scale
    # ========================================================

    if sum_ssspn > 0:

        lhat = (
            sum_ssspl
            /
            sum_ssspn
        )

    else:

        lhat = 0.0

    # --------------------------------------------------------
    # Keep k >= 1 for local expansion.
    # --------------------------------------------------------

    raw_k = int(
        np.floor(
            lhat / 2.0
        )
    )

    automatic_k = max(
        1,
        raw_k
    )

    if forced_k is None:
        k = automatic_k
        k_source = "automatic"
    else:
        k = int(forced_k)
        k_source = "forced"

    print(
        f"Automatic k from Lhat = {automatic_k}"
    )
    if forced_k is not None:
        print(
            f"Forced k used for this run = {k}"
        )

    # ========================================================
    # Safety of early-termination pruning
    #
    # still_growing=False can only be used for pruning
    # when k <= initial_lb.
    # ========================================================

    early_termination_safe = (
        k <= initial_lb
    )

    finite_rcc = (
        rcc_ub
        !=
        RCC_INF
    )

    same_count = int(
        np.sum(
            same_scc_ever
        )
    )

    escape_count = int(
        np.sum(
            escape_rcc_ever
            &
            (~same_scc_ever)
        )
    )

    total_certified = int(
        np.sum(
            finite_rcc
        )
    )

    print(
        f"Target sample count = "
        f"{target_samples}"
    )

    print(
        f"Random seed = "
        f"{random_seed}"
    )

    print(
        f"Sample count = "
        f"{sample_count}"
    )

    print(
        f"Samples with >=1 non-self reachable node = "
        f"{samples_with_reachability}"
    )

    print(
        f"Lhat (finite sampled distances; self excluded) = "
        f"{lhat:.4f}"
    )

    print(
        f"k = "
        f"{k}"
    )

    print(
        f"Initial LB "
        f"(all sampled eccentricities) = "
        f"{initial_lb}"
    )

    print(
        f"Early-termination pruning safe "
        f"(k <= LB0) = "
        f"{early_termination_safe}"
    )

    print(
        f"Same-SCC certified nodes = "
        f"{same_count}"
    )

    print(
        f"Additional escape-RCC nodes = "
        f"{escape_count}"
    )

    print(
        f"Total RCC coverage = "
        f"{total_certified}/"
        f"{num_nodes} "
        f"("
        f"{total_certified / num_nodes * 100:.2f}%"
        f")"
    )

    print(
        f"RCC construction time = "
        f"{cert_time / 60:.2f} min"
    )

    # ========================================================
    # Stage 2
    # ========================================================

    print(
        "\nStage 2: "
        f"RS-{k} scan"
    )

    with Pool(
        processes=max_workers,
        initializer=init_worker,
        initargs=(
            indptr,
            indices,
            indptr_t,
            indices_t,
            num_nodes
        )
    ) as pool:

        rs_results = pool.map(
            worker_calc_rs,
            [
                (
                    i,
                    k
                )
                for i
                in range(
                    num_nodes
                )
            ],
            chunksize=10000
        )

    # ========================================================
    # Candidate construction
    #
    # RCC pruning is always rigorous.
    #
    # still_growing=False is used as pruning only if
    # k <= initial_lb.
    # ========================================================

    if early_termination_safe:

        candidates = [
            r
            for r in rs_results
            if (
                rcc_ub[
                    r[0]
                ]
                >
                initial_lb
            )
            and
            (
                r[2] is True
            )
        ]

    else:

        # ----------------------------------------------------
        # Fallback when k > LB0:
        #
        # Local-expansion termination is not used for pruning.
        # Only RCC-certified upper bounds may remove nodes.
        # ----------------------------------------------------

        candidates = [
            r
            for r in rs_results
            if (
                rcc_ub[
                    r[0]
                ]
                >
                initial_lb
            )
        ]

    # --------------------------------------------------------
    # RS_k determines candidate order only
    # --------------------------------------------------------

    candidates.sort(
        key=lambda x: x[1]
    )

    candidate_indices = [
        c[0]
        for c in candidates
    ]

    cand_count = len(
        candidate_indices
    )

    cand_ratio = (
        cand_count
        /
        num_nodes
        *
        100.0
    )

    initial_rcc_pruned = int(
        np.sum(
            rcc_ub
            <=
            initial_lb
        )
    )

    if early_termination_safe:

        early_termination_nodes = int(
            np.sum(
                [
                    not r[2]
                    for r in rs_results
                ]
            )
        )

    else:

        early_termination_nodes = 0

    print(
        f"Initial RCC-pruned nodes = "
        f"{initial_rcc_pruned}"
    )

    print(
        f"Safe early-termination nodes = "
        f"{early_termination_nodes}"
    )

    print(
        f"Candidates = "
        f"{cand_count} "
        f"("
        f"{cand_ratio:.2f}%"
        f")"
    )

    # ========================================================
    # Stage 3
    # ========================================================

    print(
        "\nStage 3: "
        "exact verification + RCC dynamic pruning"
    )

    exact_diameter = (
        initial_lb
    )

    verified_stage3 = 0
    dynamic_pruned = 0

    batch_size = (
        max_workers * 4
    )

    with Pool(
        processes=max_workers,
        initializer=init_worker,
        initargs=(
            indptr,
            indices,
            indptr_t,
            indices_t,
            num_nodes
        )
    ) as pool:

        for i in range(
            0,
            cand_count,
            batch_size
        ):

            raw_batch = (
                candidate_indices[
                    i:
                    i + batch_size
                ]
            )

            # ------------------------------------------------
            # Rigorous RCC dynamic pruning
            # ------------------------------------------------

            batch = [
                idx
                for idx
                in raw_batch
                if (
                    rcc_ub[
                        idx
                    ]
                    >
                    exact_diameter
                )
            ]

            dynamic_pruned += (
                len(raw_batch)
                -
                len(batch)
            )

            if not batch:
                continue

            batch_res = (
                pool.map(
                    worker_final_check,
                    batch
                )
            )

            verified_stage3 += (
                len(batch)
            )

            for (
                idx,
                ecc
            ) in batch_res:

                if ecc > exact_diameter:

                    exact_diameter = (
                        ecc
                    )

                    print(
                        f"New diameter LB = "
                        f"{exact_diameter}"
                    )

    # ========================================================
    # Final
    # ========================================================

    total_time = (
        time.time()
        -
        total_start
    ) / 60.0

    print(
        "\n"
        +
        "=" * 80
    )

    print(
        "RCC EXACT DIAMETER RESULT"
    )

    print(
        "=" * 80
    )

    print(
        f"Network              : "
        f"{run_label}"
    )

    print(
        f"Diameter             : "
        f"{exact_diameter}"
    )

    print(
        f"Lhat                 : "
        f"{lhat:.4f}"
    )

    print(
        f"k                    : "
        f"{k}"
    )

    print(
        f"Initial LB           : "
        f"{initial_lb}"
    )

    print(
        f"RCC coverage         : "
        f"{total_certified / num_nodes * 100:.2f}%"
    )

    print(
        f"Candidate count      : "
        f"{cand_count}"
    )

    print(
        f"Stage-3 exact SSSP   : "
        f"{verified_stage3}"
    )

    print(
        f"Dynamic RCC-pruned   : "
        f"{dynamic_pruned}"
    )

    sampled_forward_bfs = sample_count
    sampled_reverse_bfs = sample_count
    total_full_bfs = (
        sampled_forward_bfs
        +
        sampled_reverse_bfs
        +
        verified_stage3
    )

    print(
        f"Stage-1 forward BFS  : "
        f"{sampled_forward_bfs}"
    )

    print(
        f"Stage-1 reverse BFS  : "
        f"{sampled_reverse_bfs}"
    )

    print(
        f"Total full BFS       : "
        f"{total_full_bfs}"
    )

    print(
        f"Total time           : "
        f"{total_time:.2f} min"
    )

    base_name = os.path.basename(file_name).lower()
    if largest_wcc_only and base_name == "web-stanford.txt":
        expected_diameter = 580
    else:
        expected_diameter = KNOWN_EXACT_DIAMETERS.get(base_name)

    exact_match = (
        None
        if expected_diameter is None
        else bool(exact_diameter == expected_diameter)
    )

    if expected_diameter is not None:
        print(
            f"Expected diameter    : {expected_diameter}"
        )
        print(
            f"Exact match          : {exact_match}"
        )

    print(
        "=" * 80
    )

    return {

        "Network":
            file_name,

        "Scope":
            graph_scope,

        "N":
            num_nodes,

        "Input Edge Rows":
            raw_edge_rows,

        "M":
            num_edges,

        "SCC Count":
            num_scc,

        "Target Samples":
            int(target_samples),

        "Random Seed":
            int(random_seed),

        "Sample Fingerprint":
            sample_fingerprint,

        "Workers":
            int(max_workers),

        "Sample Count":
            sample_count,

        "Reachable Samples":
            samples_with_reachability,

        "Lhat":
            round(
                lhat,
                4
            ),

        "Automatic k":
            automatic_k,

        "Forced k":
            (np.nan if forced_k is None else int(forced_k)),

        "k Source":
            k_source,

        "k":
            k,

        "Initial LB":
            initial_lb,

        "Early Termination Safe":
            early_termination_safe,

        "Same SCC Certified":
            same_count,

        "Escape RCC Additional":
            escape_count,

        "RCC Coverage (%)":
            round(
                total_certified
                /
                num_nodes
                *
                100.0,
                2
            ),

        "Initial RCC Pruned":
            initial_rcc_pruned,

        "Early Termination Nodes":
            early_termination_nodes,

        "Candidate Count":
            cand_count,

        "Candidate Ratio (%)":
            round(
                cand_ratio,
                2
            ),

        "Stage3 Exact SSSP":
            verified_stage3,

        "Stage3 Exact SSSP / N (%)":
            round(
                verified_stage3
                /
                num_nodes
                *
                100.0,
                4
            ),

        "Dynamic RCC Pruned":
            dynamic_pruned,

        "Stage1 Forward BFS":
            sampled_forward_bfs,

        "Stage1 Reverse BFS":
            sampled_reverse_bfs,

        "Total Full BFS":
            total_full_bfs,

        "Total Full BFS / N (%)":
            round(
                total_full_bfs
                /
                num_nodes
                *
                100.0,
                4
            ),

        "Weak Component Count":
            weak_component_count,

        "Largest WCC Size (full graph)":
            largest_wcc_full_size,

        "Exact Diameter":
            exact_diameter,

        "Expected Diameter":
            expected_diameter,

        "Exact Match":
            exact_match,

        "RCC Build Time (min)":
            round(
                cert_time / 60.0,
                2
            ),

        "Total Time (min)":
            round(
                total_time,
                2
            )
    }


# ============================================================
# Sensitivity-study helpers
# ============================================================

def build_sensitivity_summary(raw_df):
    """
    Aggregate repeated sensitivity runs by Network and Target Samples.

    The raw CSV remains the primary reproducibility record.  This summary is
    intended for manuscript tables and reports mean/SD for continuous workload
    measures, together with the observed range of k and the exact-match rate.
    """

    if raw_df.empty:
        return pd.DataFrame()

    rows = []

    group_cols = [
        "Network",
        "Target Samples"
    ]

    for (network, q), g in raw_df.groupby(group_cols, sort=False):

        def mean_sd(column):
            vals = pd.to_numeric(
                g[column],
                errors="coerce"
            ).dropna()

            if len(vals) == 0:
                return np.nan, np.nan

            mean_val = float(vals.mean())
            std_val = (
                float(vals.std(ddof=1))
                if len(vals) > 1
                else 0.0
            )
            return mean_val, std_val

        lhat_mean, lhat_sd = mean_sd("Lhat")
        lb_mean, lb_sd = mean_sd("Initial LB")
        rcc_mean, rcc_sd = mean_sd("RCC Coverage (%)")
        cand_mean, cand_sd = mean_sd("Candidate Ratio (%)")
        sssp_mean, sssp_sd = mean_sd("Stage3 Exact SSSP")
        sssp_pct_mean, sssp_pct_sd = mean_sd("Stage3 Exact SSSP / N (%)")
        bfs_mean, bfs_sd = mean_sd("Total Full BFS")
        bfs_pct_mean, bfs_pct_sd = mean_sd("Total Full BFS / N (%)")
        time_mean, time_sd = mean_sd("Total Time (min)")

        k_vals = pd.to_numeric(
            g["k"],
            errors="coerce"
        ).dropna().astype(int)

        d_vals = pd.to_numeric(
            g["Exact Diameter"],
            errors="coerce"
        ).dropna().astype(int)

        expected_vals = pd.to_numeric(
            g["Expected Diameter"],
            errors="coerce"
        ).dropna().astype(int)

        match_vals = g["Exact Match"].dropna()

        rows.append({
            "Network": network,
            "q": int(q),
            "Runs": int(len(g)),
            "Lhat Mean": lhat_mean,
            "Lhat SD": lhat_sd,
            "k Median": float(k_vals.median()) if len(k_vals) else np.nan,
            "k Min": int(k_vals.min()) if len(k_vals) else np.nan,
            "k Max": int(k_vals.max()) if len(k_vals) else np.nan,
            "LB0 Mean": lb_mean,
            "LB0 SD": lb_sd,
            "RCC Coverage Mean (%)": rcc_mean,
            "RCC Coverage SD": rcc_sd,
            "Candidate Ratio Mean (%)": cand_mean,
            "Candidate Ratio SD": cand_sd,
            "Stage3 SSSP Mean": sssp_mean,
            "Stage3 SSSP SD": sssp_sd,
            "Stage3 SSSP/N Mean (%)": sssp_pct_mean,
            "Stage3 SSSP/N SD": sssp_pct_sd,
            "Total Full BFS Mean": bfs_mean,
            "Total Full BFS SD": bfs_sd,
            "Total Full BFS/N Mean (%)": bfs_pct_mean,
            "Total Full BFS/N SD": bfs_pct_sd,
            "Time Mean (min)": time_mean,
            "Time SD (min)": time_sd,
            "Observed D": (
                ",".join(map(str, sorted(d_vals.unique())))
                if len(d_vals)
                else ""
            ),
            "Expected D": (
                int(expected_vals.iloc[0])
                if len(expected_vals)
                else np.nan
            ),
            "Exact Match Rate": (
                float(pd.Series(match_vals, dtype=float).mean())
                if len(match_vals)
                else np.nan
            )
        })

    return pd.DataFrame(rows)


def run_sampling_sensitivity(
    network_files,
    q_values,
    seeds,
    raw_output,
    summary_output,
    max_workers_limit=14,
    resume=False
):
    """
    Run the sentinel-sampling sensitivity experiment.

    The experiment varies only the number of sampled sentinels q and the
    random seed.  The scale rule k=max(1, floor(Lhat/2)) and every other
    algorithmic component remain unchanged.

    Results are checkpointed after every completed run so that a long batch
    can be resumed safely after interruption.
    """

    completed = set()
    all_results = []

    if resume and os.path.exists(raw_output):
        old_df = pd.read_csv(raw_output)
        all_results = old_df.to_dict("records")

        if {
            "Network",
            "Target Samples",
            "Random Seed"
        }.issubset(old_df.columns):
            for _, row in old_df.iterrows():
                completed.add((
                    str(row["Network"]),
                    int(row["Target Samples"]),
                    int(row["Random Seed"])
                ))

        print(
            f"Resume enabled: {len(completed)} completed runs loaded "
            f"from {raw_output}"
        )

    total_requested = (
        len(network_files)
        * len(q_values)
        * len(seeds)
    )

    run_counter = 0

    for network in network_files:
        for q in q_values:
            for seed in seeds:

                run_counter += 1
                key = (
                    str(network),
                    int(q),
                    int(seed)
                )

                if key in completed:
                    print(
                        f"[Sensitivity {run_counter}/{total_requested}] "
                        f"SKIP completed: network={network}, q={q}, seed={seed}"
                    )
                    continue

                print(
                    "\n"
                    + "#" * 80
                )
                print(
                    f"SENSITIVITY RUN {run_counter}/{total_requested}: "
                    f"network={network}, q={q}, seed={seed}"
                )
                print(
                    "#" * 80
                )

                res = run_single_network(
                    network,
                    largest_wcc_only=False,
                    target_samples=int(q),
                    random_seed=int(seed),
                    max_workers_limit=max_workers_limit
                )

                if res is None:
                    print(
                        f"[Warning] Run failed or file missing: {network}"
                    )
                    continue

                all_results.append(res)
                completed.add(key)

                raw_df = pd.DataFrame(all_results)
                raw_df.to_csv(
                    raw_output,
                    index=False
                )

                summary_df = build_sensitivity_summary(raw_df)
                summary_df.to_csv(
                    summary_output,
                    index=False
                )

                print(
                    f"Checkpoint saved: {os.path.abspath(raw_output)}"
                )
                print(
                    f"Summary updated: {os.path.abspath(summary_output)}"
                )

    raw_df = pd.DataFrame(all_results)
    summary_df = build_sensitivity_summary(raw_df)

    if not raw_df.empty:
        raw_df.to_csv(raw_output, index=False)
        summary_df.to_csv(summary_output, index=False)

    print(
        "\n"
        + "=" * 100
    )
    print("SAMPLING-SENSITIVITY EXPERIMENT COMPLETE")
    print("=" * 100)
    print(f"Raw results    : {os.path.abspath(raw_output)}")
    print(f"Summary results: {os.path.abspath(summary_output)}")

    if not summary_df.empty:
        print("\nSummary:")
        print(summary_df.to_string(index=False))

    return raw_df, summary_df



# ============================================================
# Paired k-threshold experiment
# ============================================================

def build_k_threshold_pairs(raw_df):
    """
    Convert raw forced-k runs into one paired row per random seed.

    The function verifies that all k variants for a seed use exactly the
    same sentinel sample, as recorded by Sample Fingerprint.  It also checks
    that pre-k quantities (Lhat, Initial LB, and RCC coverage) agree, because
    they are determined before local expansion and therefore must be identical
    within a paired experiment.
    """

    if raw_df.empty:
        return pd.DataFrame()

    required = {
        "Network", "Target Samples", "Random Seed", "Sample Fingerprint",
        "k", "Lhat", "Initial LB", "RCC Coverage (%)",
        "Candidate Count", "Candidate Ratio (%)",
        "Stage3 Exact SSSP", "Stage3 Exact SSSP / N (%)",
        "Total Full BFS", "Total Full BFS / N (%)",
        "Total Time (min)", "Exact Diameter", "Exact Match"
    }
    missing = sorted(required.difference(raw_df.columns))
    if missing:
        raise ValueError(
            "Cannot build paired k-threshold table; missing columns: "
            + ", ".join(missing)
        )

    rows = []
    group_cols = ["Network", "Target Samples", "Random Seed"]

    for keys, g in raw_df.groupby(group_cols, sort=True):
        network, q, seed = keys
        g = g.sort_values("k")

        fps = g["Sample Fingerprint"].astype(str).unique()
        same_sample = (len(fps) == 1)

        lhat_same = (g["Lhat"].nunique(dropna=False) == 1)
        lb_same = (g["Initial LB"].nunique(dropna=False) == 1)
        rcc_same = (g["RCC Coverage (%)"].nunique(dropna=False) == 1)

        row = {
            "Network": network,
            "q": int(q),
            "Seed": int(seed),
            "Sample Fingerprint": fps[0] if same_sample else "MISMATCH",
            "Same Sample Verified": bool(same_sample),
            "Pre-k Metrics Identical": bool(lhat_same and lb_same and rcc_same),
            "Lhat": float(g["Lhat"].iloc[0]),
            "Initial LB": int(g["Initial LB"].iloc[0]),
            "RCC Coverage (%)": float(g["RCC Coverage (%)"].iloc[0]),
        }

        for kval in sorted(g["k"].astype(int).unique()):
            sub = g[g["k"].astype(int) == int(kval)]
            if len(sub) != 1:
                continue
            r = sub.iloc[0]
            prefix = f"k={int(kval)}"
            row[f"{prefix} Candidate Count"] = int(r["Candidate Count"])
            row[f"{prefix} Candidate Ratio (%)"] = float(r["Candidate Ratio (%)"])
            row[f"{prefix} Stage3 SSSP"] = int(r["Stage3 Exact SSSP"])
            row[f"{prefix} Stage3 SSSP / N (%)"] = float(r["Stage3 Exact SSSP / N (%)"])
            row[f"{prefix} Total Full BFS"] = int(r["Total Full BFS"])
            row[f"{prefix} Total Full BFS / N (%)"] = float(r["Total Full BFS / N (%)"])
            row[f"{prefix} Time (min)"] = float(r["Total Time (min)"])
            row[f"{prefix} D"] = int(r["Exact Diameter"])
            row[f"{prefix} Exact Match"] = bool(r["Exact Match"]) if pd.notna(r["Exact Match"]) else np.nan

        if "k=1 Stage3 SSSP" in row and "k=2 Stage3 SSSP" in row:
            s1 = row["k=1 Stage3 SSSP"]
            s2 = row["k=2 Stage3 SSSP"]
            b1 = row["k=1 Total Full BFS"]
            b2 = row["k=2 Total Full BFS"]
            row["Stage3 Reduction k1->k2"] = int(s1 - s2)
            row["Stage3 Reduction (%)"] = (
                100.0 * (s1 - s2) / s1 if s1 > 0 else np.nan
            )
            row["Total BFS Reduction k1->k2"] = int(b1 - b2)
            row["Total BFS Reduction (%)"] = (
                100.0 * (b1 - b2) / b1 if b1 > 0 else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def build_k_threshold_summary(pair_df):
    """Create a compact aggregate summary across paired seeds."""
    if pair_df.empty:
        return pd.DataFrame()

    numeric_cols = [
        "Lhat",
        "k=1 Candidate Ratio (%)", "k=2 Candidate Ratio (%)",
        "k=1 Stage3 SSSP", "k=2 Stage3 SSSP",
        "k=1 Stage3 SSSP / N (%)", "k=2 Stage3 SSSP / N (%)",
        "k=1 Total Full BFS", "k=2 Total Full BFS",
        "k=1 Total Full BFS / N (%)", "k=2 Total Full BFS / N (%)",
        "k=1 Time (min)", "k=2 Time (min)",
        "Stage3 Reduction (%)", "Total BFS Reduction (%)"
    ]

    row = {
        "Pairs": int(len(pair_df)),
        "All Same Sample Verified": bool(pair_df["Same Sample Verified"].all()),
        "All Pre-k Metrics Identical": bool(pair_df["Pre-k Metrics Identical"].all()),
    }

    for col in numeric_cols:
        if col not in pair_df.columns:
            continue
        vals = pd.to_numeric(pair_df[col], errors="coerce").dropna()
        if len(vals):
            row[f"{col} Mean"] = float(vals.mean())
            row[f"{col} SD"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    if "k=1 D" in pair_df.columns:
        row["k=1 D Values"] = ",".join(map(str, sorted(pair_df["k=1 D"].dropna().astype(int).unique())))
    if "k=2 D" in pair_df.columns:
        row["k=2 D Values"] = ",".join(map(str, sorted(pair_df["k=2 D"].dropna().astype(int).unique())))

    return pd.DataFrame([row])


def run_wikitalk_k_threshold(
    dataset="WikiTalk.txt",
    q=500,
    seeds=None,
    k_values=None,
    raw_output="wikitalk_k_threshold_raw.csv",
    paired_output="wikitalk_k_threshold_pairs.csv",
    summary_output="wikitalk_k_threshold_summary.csv",
    max_workers_limit=14,
    resume=False
):
    """
    Paired Wiki-Talk threshold experiment.

    For each seed, the same q and seed are used for every forced k.  Because
    run_single_network restarts np.random.default_rng(seed) and draws q
    sentinels identically, the sentinel set is exactly the same within each
    pair.  Sample Fingerprint is checked afterward as an explicit safeguard.
    """

    if seeds is None:
        seeds = DEFAULT_THRESHOLD_SEEDS
    if k_values is None:
        k_values = DEFAULT_THRESHOLD_K_VALUES

    completed = set()
    all_results = []

    if resume and os.path.exists(raw_output):
        old_df = pd.read_csv(raw_output)
        all_results = old_df.to_dict("records")
        needed = {"Random Seed", "k"}
        if needed.issubset(old_df.columns):
            for _, row in old_df.iterrows():
                completed.add((int(row["Random Seed"]), int(row["k"])))
        print(
            f"Resume enabled: {len(completed)} completed forced-k runs loaded "
            f"from {raw_output}"
        )

    total = len(seeds) * len(k_values)
    counter = 0

    for seed in seeds:
        for kval in k_values:
            counter += 1
            key = (int(seed), int(kval))

            if key in completed:
                print(
                    f"[k-threshold {counter}/{total}] SKIP completed: "
                    f"seed={seed}, forced_k={kval}"
                )
                continue

            print("\n" + "#" * 80)
            print(
                f"WIKITALK PAIRED K-THRESHOLD RUN {counter}/{total}: "
                f"q={q}, seed={seed}, forced_k={kval}"
            )
            print("#" * 80)

            res = run_single_network(
                dataset,
                largest_wcc_only=False,
                target_samples=int(q),
                random_seed=int(seed),
                max_workers_limit=max_workers_limit,
                forced_k=int(kval)
            )

            if res is None:
                print(f"[Warning] Run failed or file missing: {dataset}")
                continue

            res["Experiment"] = "paired-k-threshold"
            all_results.append(res)
            completed.add(key)

            raw_df = pd.DataFrame(all_results)
            raw_df.to_csv(raw_output, index=False)
            pair_df = build_k_threshold_pairs(raw_df)
            pair_df.to_csv(paired_output, index=False)
            summary_df = build_k_threshold_summary(pair_df)
            summary_df.to_csv(summary_output, index=False)

            print(f"Checkpoint saved: {os.path.abspath(raw_output)}")
            print(f"Paired table updated: {os.path.abspath(paired_output)}")

    raw_df = pd.DataFrame(all_results)
    pair_df = build_k_threshold_pairs(raw_df)
    summary_df = build_k_threshold_summary(pair_df)

    if not raw_df.empty:
        raw_df.to_csv(raw_output, index=False)
        pair_df.to_csv(paired_output, index=False)
        summary_df.to_csv(summary_output, index=False)

    if not pair_df.empty:
        bad_sample = pair_df[~pair_df["Same Sample Verified"]]
        if len(bad_sample):
            raise RuntimeError(
                "Paired experiment invalid: at least one seed used different "
                "sentinel samples across forced-k runs."
            )

        bad_pre = pair_df[~pair_df["Pre-k Metrics Identical"]]
        if len(bad_pre):
            raise RuntimeError(
                "Paired experiment invalid: at least one seed has different "
                "pre-k metrics across forced-k runs."
            )

    print("\n" + "=" * 100)
    print("WIKITALK PAIRED K-THRESHOLD EXPERIMENT COMPLETE")
    print("=" * 100)
    print(f"Raw results    : {os.path.abspath(raw_output)}")
    print(f"Paired results : {os.path.abspath(paired_output)}")
    print(f"Summary        : {os.path.abspath(summary_output)}")

    if not pair_df.empty:
        print("\nPaired results:")
        print(pair_df.to_string(index=False))
    if not summary_df.empty:
        print("\nAggregate summary:")
        print(summary_df.to_string(index=False))

    return raw_df, pair_df, summary_df


# ============================================================
# Command-line interface
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Exact directed-diameter computation with RCC, plus a "
            "sentinel-sampling sensitivity mode."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "Run a single network file. Example: "
            "--dataset web-Google.txt --q 250 --seed 2024"
        )
    )

    parser.add_argument(
        "--q",
        type=int,
        default=500,
        help="Number of sampled sentinels for a single run (default: 500)."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for sentinel sampling in a single run (default: 2026)."
    )

    parser.add_argument(
        "--force-k",
        type=int,
        default=None,
        help=(
            "Force the local expansion horizon k for a single --dataset run. "
            "If omitted, k=max(1,floor(Lhat/2)) is used."
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=14,
        help="Maximum worker processes used inside one run (default: 14)."
    )

    parser.add_argument(
        "--largest-wcc-only",
        action="store_true",
        help="For --dataset mode, restrict computation to the largest WCC."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional CSV path for a single --dataset run."
    )

    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Run the sentinel-sampling sensitivity experiment."
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_SENSITIVITY_NETWORKS,
        help=(
            "Network files used by --sensitivity. Default: "
            "web-Stanford.txt web-Google.txt pokec.txt WikiTalk.txt"
        )
    )

    parser.add_argument(
        "--q-values",
        nargs="+",
        type=int,
        default=DEFAULT_SENSITIVITY_Q,
        help="Sentinel sample sizes for --sensitivity (default: 100 250 500 1000)."
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SENSITIVITY_SEEDS,
        help="Sampling seeds for --sensitivity (default: 2022 2023 2024 2025 2026)."
    )

    parser.add_argument(
        "--raw-output",
        type=str,
        default="sampling_sensitivity_raw.csv",
        help="Raw per-run sensitivity CSV."
    )

    parser.add_argument(
        "--summary-output",
        type=str,
        default="sampling_sensitivity_summary.csv",
        help="Aggregated sensitivity CSV."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume --sensitivity from an existing raw-output CSV."
    )

    parser.add_argument(
        "--wikitalk-k-threshold",
        action="store_true",
        help=(
            "Run the paired Wiki-Talk threshold experiment with identical "
            "sentinel samples and forced k values."
        )
    )

    parser.add_argument(
        "--threshold-dataset",
        type=str,
        default="WikiTalk.txt",
        help="Dataset for the paired k-threshold test (default: WikiTalk.txt)."
    )

    parser.add_argument(
        "--threshold-q",
        type=int,
        default=DEFAULT_THRESHOLD_Q,
        help="Sentinel sample size for the paired k-threshold test (default: 500)."
    )

    parser.add_argument(
        "--threshold-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_THRESHOLD_SEEDS,
        help="Seeds for the paired k-threshold test (default: 2022 2023 2024 2025 2026)."
    )

    parser.add_argument(
        "--threshold-k-values",
        nargs="+",
        type=int,
        default=DEFAULT_THRESHOLD_K_VALUES,
        help="Forced k values for paired test (default: 1 2)."
    )

    parser.add_argument(
        "--threshold-raw-output",
        type=str,
        default="wikitalk_k_threshold_raw.csv",
        help="Raw output CSV for paired k-threshold runs."
    )

    parser.add_argument(
        "--threshold-paired-output",
        type=str,
        default="wikitalk_k_threshold_pairs.csv",
        help="One-row-per-seed paired output CSV."
    )

    parser.add_argument(
        "--threshold-summary-output",
        type=str,
        default="wikitalk_k_threshold_summary.csv",
        help="Aggregate paired k-threshold summary CSV."
    )

    parser.add_argument(
        "--skip-stanford-wcc-check",
        action="store_true",
        help="In the default eight-network mode, skip the Stanford largest-WCC check."
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    freeze_support()
    args = parse_args()

    # --------------------------------------------------------
    # Paired Wiki-Talk k-threshold mode
    # --------------------------------------------------------
    if args.wikitalk_k_threshold:

        run_wikitalk_k_threshold(
            dataset=args.threshold_dataset,
            q=args.threshold_q,
            seeds=args.threshold_seeds,
            k_values=args.threshold_k_values,
            raw_output=args.threshold_raw_output,
            paired_output=args.threshold_paired_output,
            summary_output=args.threshold_summary_output,
            max_workers_limit=args.workers,
            resume=args.resume
        )

    # --------------------------------------------------------
    # Sensitivity mode
    # --------------------------------------------------------
    elif args.sensitivity:

        run_sampling_sensitivity(
            network_files=args.datasets,
            q_values=args.q_values,
            seeds=args.seeds,
            raw_output=args.raw_output,
            summary_output=args.summary_output,
            max_workers_limit=args.workers,
            resume=args.resume
        )

    # --------------------------------------------------------
    # Single-network parameterized mode
    # --------------------------------------------------------
    elif args.dataset is not None:

        res = run_single_network(
            args.dataset,
            largest_wcc_only=args.largest_wcc_only,
            target_samples=args.q,
            random_seed=args.seed,
            max_workers_limit=args.workers,
            forced_k=args.force_k
        )

        if res is not None:
            output_file = (
                args.output
                if args.output is not None
                else "rcc_single_result.csv"
            )

            pd.DataFrame([res]).to_csv(
                output_file,
                index=False
            )

            print(
                f"\nSingle-run result saved to: "
                f"{os.path.abspath(output_file)}"
            )

    # --------------------------------------------------------
    # Original eight-network experiment (backward compatible)
    # --------------------------------------------------------
    else:

        all_results = []
        stanford_wcc_verification = None

        for net in DEFAULT_NETWORK_FILES:

            res = run_single_network(
                net,
                target_samples=args.q,
                random_seed=args.seed,
                max_workers_limit=args.workers
            )

            if res is not None:

                all_results.append(res)

                pd.DataFrame(all_results).to_csv(
                    "rcc_exact_results_backup.csv",
                    index=False
                )

                # Web-Stanford graph-scope check retained from the original
                # script.  This is not part of the sampling-sensitivity study.
                if (
                    not args.skip_stanford_wcc_check
                    and os.path.basename(net).lower() == "web-stanford.txt"
                ):

                    stanford_wcc_verification = run_single_network(
                        net,
                        largest_wcc_only=True,
                        target_samples=args.q,
                        random_seed=args.seed,
                        max_workers_limit=args.workers
                    )

                    if stanford_wcc_verification is not None:

                        pd.DataFrame(
                            [stanford_wcc_verification]
                        ).to_csv(
                            "Web_Stanford_largest_WCC_verification.csv",
                            index=False
                        )

                        print("\n" + "=" * 80)
                        print("WEB-STANFORD LARGEST-WCC VERIFICATION OUTPUT")
                        print("=" * 80)
                        print(
                            f"Largest-WCC nodes    : "
                            f"{stanford_wcc_verification['N']}"
                        )
                        print(
                            f"Largest-WCC edges    : "
                            f"{stanford_wcc_verification['M']}"
                        )
                        print(
                            f"Exact diameter       : "
                            f"{stanford_wcc_verification['Exact Diameter']}"
                        )
                        print(
                            "Saved to              : "
                            "Web_Stanford_largest_WCC_verification.csv"
                        )
                        print("=" * 80)

        if all_results:

            final_df = pd.DataFrame(all_results)

            print("\n" + "=" * 180)
            print("FINAL RCC EXACT-DIAMETER RESULTS")
            print("=" * 180)
            print(final_df.to_string(index=False))
            print("=" * 180)

            output_file = "rcc_exact_results.csv"
            final_df.to_csv(output_file, index=False)

            print(
                f"\nResults saved to: "
                f"{os.path.abspath(output_file)}"
            )
