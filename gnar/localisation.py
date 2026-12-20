"""
Localisation of the extreme eigenvectors of the kappa-NAR network matrix W_kappa = D^{-kappa} A.

In kappa-NAR, Phi = alpha I + (b / rho_kappa) W_kappa, so Phi and W_kappa have the same eigenvectors. W_kappa is not
symmetric, but it is similar to S_kappa = D^{-kappa/2} A D^{-kappa/2}: if S_kappa u = s u, then v = D^{-kappa/2} u is a
RIGHT eigenvector of W_kappa with the same eigenvalue. All eigenvectors here are right eigenvectors of W_kappa, normalised
so that sum_i v_i^2 = 1 (the weight of node i is v_i^2).

The mode of Phi that decays most slowly is the one with the largest |alpha + (b / rho_kappa) s|, so it comes from one of
the two ends of the spectrum of S_kappa: the top (s = rho_kappa; always when alpha >= 0 and b > 0) or the bottom
(s = s_min; possible when alpha < 0 or b < 0), see leading_end.

Also: a fast erased configuration model with power-law degrees, the max K-core, degree-preserving rewiring, and a
parallel finite-size scan over (gamma, kappa) on power-law graphs, in the sense of Castellano & Pastor-Satorras (2017).
Graphs are unweighted and undirected (symmetric 0/1 scipy sparse arrays).

Lorenz-curve measures of the top eigenvector (the slowest mode when alpha >= 0 and b > 0). With p_i = v_i^2 (sum 1):
- the Lorenz curve y(x): the weight held by the heaviest fraction x of the nodes;
- the concentration L = sum_r (p_(r) - 1/N) log10(N / r), with p_(1) >= p_(2) >= ... (concentration_L): 0 for a uniform
  vector, about log10(N / m) for a vector spread evenly over m nodes. Up to a term of order log(N) / N it equals the mean
  over weight levels y of log10(y / x(y)), the average horizontal gap in decades between the curve and the uniform line on
  a log-x Lorenz plot;
- dL = L - L(reference), with reference the mean-field vector p_i ~ k_i^{2(1 - kappa)} (mean_field_weights) or, for a
  real graph, the node-wise mean eigenvector of degree-preserving rewirings;
- the excess weight dw_S = w_S - w_S(reference) on a node set S: a hub star (hub + neighbours), the union of the stars of
  the largest hubs, the max K-core (lorenz_measures), and the classes hub / multi-hub / core / below mean field built on
  them (classify_localisation).

Predictions of the top eigenvalue and of the largest hub's star weight from the degrees alone, with no graph:
- hub_bulk_prediction, hub_bulk_two_mode, two_mode_from_degrees: closed forms built on the rank-one mean field
  p_ij = d_i d_j / (N <d>). Valid for one dominant hub below the structural cutoff sqrt(<d> N);
- hub_star_from_degrees: the same question with the link probabilities of a simple graph, p_ij = x_i x_j / (1 + x_i x_j)
  (link_probabilities), which stay below 1. It covers hubs above the structural cutoff and takes any degree sequence, at
  the price of a small numerical eigenproblem over the distinct degrees.
"""
from __future__ import annotations

import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence, eigs, eigsh

from gnar.utils.graphs import powerlaw_degree_sequence

__all__ = ["largest_component", "adjacency_from_edges", "erased_configuration_adjacency", "max_kcore",
           "rewire_degree_preserving", "extreme_eigenpairs", "localisation_measures", "phi_extreme_eigenvalues",
           "leading_end", "scan_powerlaw", "summarise_scan", "reference_graphs_measures", "mean_field_weights",
           "lorenz_curve", "lorenz_index", "concentration_L", "half_weight_fraction", "lorenz_measures",
           "classify_localisation", "scan_lorenz", "summarise_lorenz", "real_graph_lorenz", "LORENZ_X_LIN",
           "LORENZ_X_LOG", "LOCALISATION_CLASSES", "typical_max_degree", "hub_bulk_prediction", "hub_bulk_two_mode",
           "two_mode_from_degrees", "link_probabilities", "hub_star_from_degrees", "scan_hub_star", "sender_weights", "SIDES"]

DENSE_MAX_N = 2000          # below this size, eigenproblems are solved densely (exact, both ends at once)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


# ------------------------------------------------------------------------------------------------------------- graphs
def _csr(A) -> sp.csr_array:
    return sp.csr_array(A, dtype=float)


def _degrees(A) -> np.ndarray:
    return np.asarray(A.sum(axis=1)).ravel()


def largest_component(A) -> tuple[sp.csr_array, np.ndarray]:
    """The subgraph of the largest connected component, and the indices of its nodes in A."""
    A = _csr(A)
    _, lab = connected_components(A, directed=False)
    idx = np.flatnonzero(lab == np.bincount(lab).argmax())
    return A[idx][:, idx].tocsr(), idx


def adjacency_from_edges(i, j, n: int) -> sp.csr_array:
    """Symmetric 0/1 adjacency of n nodes from edge lists i, j: self-loops dropped, repeated edges kept once."""
    i, j = np.asarray(i), np.asarray(j)
    keep = i != j
    i, j = i[keep], j[keep]
    A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def erased_configuration_adjacency(n: int, gamma: float, d_min: int = 3, d_max: int | None = None,
                                   seed=None) -> sp.csr_array:
    """
    Erased configuration model with power-law degrees, as gnar.utils.graphs.powerlaw_configuration_graph but without
    networkx (fast up to millions of nodes): degrees from P(d) ~ d^-gamma on {d_min, ..., d_max}, stubs paired uniformly
    at random, self-loops and multi-edges erased, largest connected component kept (so the result can have slightly
    fewer than n nodes and a few degrees below d_min).

    Params:
        d_max: maximum degree. None means n - 1 (no cutoff); int(sqrt(n)) is the structural cutoff.
        seed: anything accepted by np.random.default_rng.
    """
    rng = np.random.default_rng(seed)
    deg = powerlaw_degree_sequence(n, gamma, d_min=d_min, d_max=n - 1 if d_max is None else d_max, rng=rng)
    stubs = np.repeat(np.arange(n), deg)
    rng.shuffle(stubs)
    return largest_component(adjacency_from_edges(stubs[0::2], stubs[1::2], n))[0]


def max_kcore(A) -> tuple[np.ndarray, int]:
    """Nodes of the max K-core (the deepest non-empty k-core) and its k, by bisection on k with vectorised pruning."""
    A = _csr(A)
    deg = _degrees(A)

    def core(k):
        alive = deg >= k
        while True:
            new = alive & (A @ alive.astype(float) >= k)
            if new.sum() == alive.sum():
                return new
            alive = new

    lo, hi = 1, int(deg.max())
    best = core(lo)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        c = core(mid)
        if c.any():
            lo, best = mid, c
        else:
            hi = mid - 1
    return np.flatnonzero(best), lo


def rewire_degree_preserving(A, swaps_per_edge: float = 10, seed=None, return_index: bool = False):
    """
    Maslov-Sneppen rewiring: repeated double edge swaps (a, b), (c, d) -> (a, d), (c, b), rejecting swaps that would
    create self-loops or repeated edges, until swaps_per_edge * (number of edges) swaps have been accepted. Every node
    keeps its degree exactly. Swaps are drawn in batches of disjoint edge pairs (a swap whose new edge also appears in
    another swap of the same batch is rejected). Returns the largest connected component (rewiring can split the graph),
    and with return_index=True also the indices in A of its nodes.
    """
    rng = np.random.default_rng(seed)
    A = _csr(A)
    n = A.shape[0]
    T = sp.triu(A, 1).tocoo()
    u, v = T.row.astype(np.int64), T.col.astype(np.int64)
    E = len(u)
    if E < 2:
        out = largest_component(A)
        return out if return_index else out[0]

    def key(x, y):
        return np.minimum(x, y) * n + np.maximum(x, y)

    keys = np.sort(key(u, v))

    def exists(k):
        pos = np.minimum(np.searchsorted(keys, k), E - 1)
        return keys[pos] == k

    target, done, batch = swaps_per_edge * E, 0, max(1, E // 20)
    while done < target:
        e = rng.choice(E, size=2 * batch, replace=False)
        e1, e2 = e[:batch], e[batch:]
        flip = rng.random(batch) < 0.5                       # random orientation of the second edge
        a, b = u[e1], v[e1]
        c, d = np.where(flip, v[e2], u[e2]), np.where(flip, u[e2], v[e2])
        k1, k2 = key(a, d), key(c, b)
        ok = (a != d) & (c != b) & (k1 != k2) & ~exists(k1) & ~exists(k2)
        cand = np.r_[k1[ok], k2[ok]]
        uniq, cnt = np.unique(cand, return_counts=True)
        dup = uniq[cnt > 1]
        if len(dup):
            ok &= ~(np.isin(k1, dup) | np.isin(k2, dup))
        u[e1[ok]], v[e1[ok]] = a[ok], d[ok]
        u[e2[ok]], v[e2[ok]] = c[ok], b[ok]
        keys = np.sort(key(u, v))
        done += int(ok.sum())
    out = largest_component(adjacency_from_edges(u, v, n))
    return out if return_index else out[0]


# -------------------------------------------------------------------------------------------------------- eigenpairs
def _symmetrised(A, deg, kappa) -> sp.csr_array:
    h = deg ** (-kappa / 2)
    return (sp.diags(h) @ A @ sp.diags(h)).tocsr()


def _arpack(S, which, v0):
    try:
        val, vec = eigsh(S, k=1, which=which, v0=v0, tol=1e-9, maxiter=50000)
    except ArpackNoConvergence:
        val, vec = eigsh(S, k=1, which=which, v0=v0, tol=1e-7, ncv=min(S.shape[0] - 1, 80), maxiter=200000)
    return float(val[0]), vec[:, 0]


def _extreme_eigenvalue(S, end: str) -> float:
    """Largest (end='top') or smallest (end='bottom') eigenvalue of a small or sparse symmetric matrix."""
    m = S.shape[0]
    if m == 1:
        return float(S.toarray()[0, 0])
    if m <= DENSE_MAX_N:
        w = np.linalg.eigvalsh(S.toarray())
        return float(w[-1] if end == "top" else w[0])
    v0 = np.ones(m) if end == "top" else np.random.default_rng(0).standard_normal(m)
    return _arpack(S, "LA" if end == "top" else "SA", v0)[0]


def extreme_eigenpairs(A, kappa: float, ends=("top", "bottom")) -> dict:
    """
    The extreme eigenpairs of W_kappa = D^{-kappa} A, as {end: (s, v2)}: s the eigenvalue (rho_kappa for 'top', s_min
    for 'bottom') and v2 the squared right eigenvector, normalised to sum 1. Dense for N <= DENSE_MAX_N, ARPACK otherwise.
    For kappa = 1 the top pair is exact without computation: D^-1 A is row-stochastic, rho = 1 and v is uniform.
    """
    A = _csr(A)
    deg = _degrees(A)
    N = len(deg)
    h = deg ** (-kappa / 2)
    S = _symmetrised(A, deg, kappa)
    out = {}
    if N <= DENSE_MAX_N:
        w, U = np.linalg.eigh(S.toarray())
        pairs = {"top": (w[-1], U[:, -1]), "bottom": (w[0], U[:, 0])}
    for end in ends:
        if end == "top" and kappa == 1.0:
            out[end] = (1.0, np.full(N, 1.0 / N))
            continue
        if N <= DENSE_MAX_N:
            s, u = pairs[end]
        elif end == "top":
            s, u = _arpack(S, "LA", deg ** (1 - kappa / 2))        # positive start, close to the annealed guess
        else:
            s, u = _arpack(S, "SA", np.random.default_rng(0).standard_normal(N))
        v2 = (h * u) ** 2
        out[end] = (float(s), v2 / v2.sum())
    return out


def localisation_measures(A, kappas, ends=("top", "bottom")) -> pd.DataFrame:
    """
    For every kappa and end of the spectrum, how localised the extreme right eigenvector v of D^{-kappa} A is and where.

    Graph-level columns (the same for every kappa): N, mean_deg, max_deg, d2d (= <d^2>/<d>), core_k (k of the max
    K-core), f_star (fraction of nodes in the largest hub + its neighbours), f_core (fraction in the max K-core).
    Per (kappa, end): eigenvalue s, rho (top eigenvalue), ratio = s / rho, ipr = sum v_i^4 (with sum v_i^2 = 1), eff_frac
    = (1 / ipr) / N, w_star / w_core = weight of v^2 on the star / the max K-core, and r_star / r_core = |extreme
    eigenvalue at the same end of the subgraph alone| / |s|, i.e. how much of the eigenvalue the subgraph produces on its
    own (the matrix restricted to the subgraph, with full-graph degrees). The star keeps only the hub-neighbour edges, so
    its spectrum is +-sqrt(sum_j q^-kappa d_j^-kappa) (q = hub degree).
    """
    A = _csr(A)
    deg = _degrees(A)
    N = len(deg)
    hub = int(np.argmax(deg))
    star = np.r_[hub, A[[hub]].indices]
    core, core_k = max_kcore(A)
    base = dict(N=N, mean_deg=deg.mean(), max_deg=deg.max(), d2d=np.mean(deg ** 2) / deg.mean(), core_k=core_k,
                f_star=len(star) / N, f_core=len(core) / N)
    rows = []
    for kappa in kappas:
        kappa = float(kappa)
        pairs = extreme_eigenpairs(A, kappa, ends=tuple(dict.fromkeys(("top",) + tuple(ends))))
        rho = pairs["top"][0]
        lam_star = np.sqrt(np.sum(deg[hub] ** -kappa * deg[star[1:]] ** -kappa))
        S_core = _symmetrised(A, deg, kappa)[core][:, core]
        for end in ends:
            s, v2 = pairs[end]
            rows.append(dict(kappa=kappa, end=end, eigenvalue=s, rho=rho, ratio=s / rho, ipr=np.sum(v2 ** 2),
                             eff_frac=1 / np.sum(v2 ** 2) / N, w_star=v2[star].sum(), w_core=v2[core].sum(),
                             r_star=lam_star / abs(s), r_core=abs(_extreme_eigenvalue(S_core, end)) / abs(s), **base))
    return pd.DataFrame(rows)


def phi_extreme_eigenvalues(alpha, b, s_min_ratio):
    """Eigenvalues of Phi = alpha I + (b / rho) W at the two ends of the spectrum of W: (alpha + b, alpha + b * s_min /
    rho). s_min_ratio = s_min / rho (between -1 and 0). Every other eigenvalue of Phi lies between these two."""
    alpha, b, r = np.asarray(alpha, float), np.asarray(b, float), np.asarray(s_min_ratio, float)
    return alpha + b, alpha + b * r


def leading_end(alpha, b, s_min_ratio):
    """'top' or 'bottom': the end of the spectrum of S_kappa giving the eigenvalue of Phi with the largest modulus (the
    slowest mode). 'top' whenever alpha >= 0 and b > 0. Ties go to 'top'. Works elementwise on arrays."""
    top, bottom = phi_extreme_eigenvalues(alpha, b, s_min_ratio)
    return np.where(np.abs(top) >= np.abs(bottom), "top", "bottom")


# -------------------------------------------------------------------------------------------------------------- scans
def _scan_task(task) -> pd.DataFrame:
    n, gamma, rep, d_min, cutoff, kappas, ends, seed = task
    ss = np.random.SeedSequence([seed, int(round(gamma * 1000)), n, rep, d_min])
    d_max = None if cutoff == "none" else int(np.sqrt(n))
    A = erased_configuration_adjacency(n, gamma, d_min=d_min, d_max=d_max, seed=np.random.default_rng(ss))
    df = localisation_measures(A, kappas, ends)
    df.insert(0, "rep", rep)
    df.insert(0, "gamma", gamma)
    df.insert(0, "n", n)
    return df


def _run_parallel(func, tasks, n_jobs, progress, label=""):
    out, t0 = [], time.time()
    if n_jobs == 1:
        it = map(func, tasks)
        pool = None
    else:
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})            # one BLAS thread per worker (inherited at spawn)
        try:
            pool = get_context("spawn").Pool(n_jobs)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        it = pool.imap_unordered(func, tasks, chunksize=1)
    try:
        step = max(1, len(tasks) // 20)
        for i, res in enumerate(it, 1):
            out.append(res)
            if progress and (i % step == 0 or i == len(tasks)):
                print(f"{label}{i}/{len(tasks)} done ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def scan_powerlaw(gammas, kappas, sizes, reps: int, d_min: int = 3, cutoff: str = "none", ends=("top", "bottom"),
                  n_jobs: int | None = None, seed: int = 0, progress: bool = True) -> pd.DataFrame:
    """
    Finite-size scan: for every gamma, size n and replicate, one erased configuration graph (localisation_measures on it
    for all kappas, so the graphs are shared across kappa). cutoff: 'none' (d_max = n - 1) or 'sqrt' (d_max = sqrt(n)).
    Runs in n_jobs processes (default: all CPUs but two); largest graphs first. Returns one row per (n, gamma, rep, kappa,
    end); n is the requested size and N the size of the largest component actually analysed.
    """
    if cutoff not in ("none", "sqrt"):
        raise ValueError("cutoff must be 'none' or 'sqrt'.")
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    kappas = [float(k) for k in kappas]
    tasks = [(int(n), float(g), r, d_min, cutoff, kappas, tuple(ends), seed)
             for n in sorted(sizes, reverse=True) for g in gammas for r in range(reps)]
    out = _run_parallel(_scan_task, tasks, n_jobs, progress, label=f"[cutoff {cutoff}] ")
    return pd.concat(out, ignore_index=True).sort_values(["end", "gamma", "n", "rep", "kappa"]).reset_index(drop=True)


def summarise_scan(df: pd.DataFrame, n_fit_min: int = 10_000) -> pd.DataFrame:
    """
    One row per (end, gamma, kappa): tau = -slope of mean log IPR against mean log N over the sizes n >= n_fit_min
    (IPR ~ N^-tau: 0 = localised on a finite set of nodes, 1 = spread over all), and at the largest size the means of
    w_star, w_core, f_star, f_core, r_star, r_core, ratio and the geometric-mean IPR, plus the concentrations
    c_star = log10(w_star / f_star), c_core = log10(w_core / f_core) and core_trivial (max K-core > half the graph).
    """
    keys = ["end", "gamma", "kappa"]
    g = df.assign(log_ipr=np.log(df["ipr"]), log_N=np.log(df["N"]))
    per = g.groupby(keys + ["n"], as_index=False)[["log_ipr", "log_N"]].mean()
    fit = per[per["n"] >= n_fit_min]
    tau = {k: (-np.polyfit(s["log_N"], s["log_ipr"], 1)[0] if len(s) >= 2 else np.nan)
           for k, s in fit.groupby(keys)}
    big = g[g["n"] == g["n"].max()]
    out = big.groupby(keys).agg(ipr=("log_ipr", lambda s: float(np.exp(s.mean()))), eff_frac=("eff_frac", "mean"),
                                w_star=("w_star", "mean"), w_core=("w_core", "mean"), f_star=("f_star", "mean"),
                                f_core=("f_core", "mean"), r_star=("r_star", "mean"), r_core=("r_core", "mean"),
                                ratio=("ratio", "mean"), core_k=("core_k", "mean"), N=("N", "mean")).reset_index()
    out["tau"] = [tau.get(k, np.nan) for k in zip(out["end"], out["gamma"], out["kappa"])]
    out["c_star"] = np.log10(out["w_star"].clip(lower=1e-300) / out["f_star"])
    out["c_core"] = np.log10(out["w_core"].clip(lower=1e-300) / out["f_core"])
    out["core_trivial"] = out["f_core"] > 0.5
    return out


# --------------------------------------------------------------------------------------------- real graphs vs nulls
def _reference_task(task) -> pd.DataFrame:
    model, rep, payload, kappas, ends, seed = task
    rng = np.random.default_rng(np.random.SeedSequence([seed, rep, 0 if model == "rewired" else 1]))
    if model == "real":
        A = payload
    elif model == "rewired":
        A, swaps = payload
        A = rewire_degree_preserving(A, swaps_per_edge=swaps, seed=rng)
    else:
        n, gamma, d_min = payload
        A = erased_configuration_adjacency(n, gamma, d_min=d_min, d_max=None, seed=rng)
    df = localisation_measures(A, kappas, ends)
    df.insert(0, "rep", rep)
    df.insert(0, "model", model)
    return df


def reference_graphs_measures(A, kappas, gamma: float, reps: int = 20, swaps_per_edge: float = 10,
                              ends=("top", "bottom"), n_jobs: int | None = None, seed: int = 0,
                              progress: bool = False) -> pd.DataFrame:
    """
    localisation_measures on a real graph A (model 'real') and on two families of reference graphs, reps each:
    'rewired' = degree-preserving rewiring of A (same degrees, random wiring); 'powerlaw' = erased configuration model
    with the same number of nodes, the same minimum degree, power-law exponent gamma and no degree cutoff.
    """
    A = _csr(A)
    deg = _degrees(A)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    kappas = [float(k) for k in kappas]
    tasks = [("real", 0, A, kappas, tuple(ends), seed)]
    tasks += [("rewired", r, (A, swaps_per_edge), kappas, tuple(ends), seed) for r in range(reps)]
    tasks += [("powerlaw", r, (A.shape[0], float(gamma), int(deg.min())), kappas, tuple(ends), seed)
              for r in range(reps)]
    return pd.concat(_run_parallel(_reference_task, tasks, n_jobs, progress), ignore_index=True)


# ------------------------------------------------------------------------------- Lorenz-curve measures (top end only)
LORENZ_X_LIN = np.linspace(0.0, 1.0, 201)            # node fractions for the linear Lorenz plot
LORENZ_X_LOG = np.geomspace(1e-6, 1.0, 361)          # node fractions for the log-x Lorenz plot
LOCALISATION_CLASSES = ("hub", "multi-hub", "core", "below mean field", "none")
_CURVE_KEYS = ("y_lin", "y_log", "ref_lin", "ref_log", "y_rel")


SIDES = ("receivers", "senders")


def _check_side(side: str) -> None:
    if side not in SIDES:
        raise ValueError("side must be 'receivers' or 'senders'.")


def mean_field_weights(deg, kappa: float, side: str = "receivers") -> np.ndarray:
    """The mean-field (annealed) top eigenvector weights of D^{-kappa} A, normalised to sum 1: for the receivers (right
    eigenvector) p_i ~ d_i^{2(1 - kappa)}; for the senders (left eigenvector, sender_weights) l_i ~ d_i^2 at every kappa.
    (On an uncorrelated graph S_kappa is close to rank one with eigenvector u_i ~ d_i^{1 - kappa/2}; v = D^{-kappa/2} u
    and w = D^{kappa/2} u.)"""
    _check_side(side)
    q = np.asarray(deg, float) ** (2.0 * (1.0 - kappa) if side == "receivers" else 2.0)
    return q / q.sum()


def sender_weights(deg, receiver_weights, kappa: float) -> np.ndarray:
    """
    Weights of the LEFT top eigenvector of D^{-kappa} A from those of the right one. The left eigenvector is
    w = D^kappa v, so l_i = w_i^2 / sum(w^2) ~ d_i^{2 kappa} v_i^2. In kappa-NAR the slowest mode is the exact AR(1)
    factor f_t = w'(X_t - mu), driven by w' eps_t: l_i is the share of that driving noise that enters at node i (the
    senders), as v_i^2 is the share of the mode's variance that node i carries (the receivers). receiver_weights may have
    zeros (nodes left out); the result sums to 1.
    """
    w = np.asarray(deg, float) ** (2.0 * kappa) * np.asarray(receiver_weights, float)
    return w / w.sum()


def _norm(p) -> np.ndarray:
    p = np.asarray(p, float)
    return p / p.sum()


def lorenz_curve(p, q=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Lorenz curve of the weights p relative to the reference weights q: nodes sorted by p_i / q_i (largest first), x the
    cumulative share of q and y the cumulative share of p, both starting at 0. With q None (uniform), x is the fraction of
    nodes, largest p first. p = q gives the bisector.
    """
    p = _norm(p)
    q = np.full_like(p, 1.0 / len(p)) if q is None else _norm(q)
    order = np.argsort(-(p / q), kind="stable")
    return np.r_[0.0, np.cumsum(q[order])], np.r_[0.0, np.cumsum(p[order])]


def lorenz_index(x, y) -> float:
    """Twice the signed area between a Lorenz curve and the bisector: the Gini coefficient for a uniform reference."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(2.0 * np.sum((y[1:] + y[:-1] - x[1:] - x[:-1]) / 2.0 * np.diff(x)))


def concentration_L(p) -> float:
    """
    L = sum_r (p_(r) - 1/N) log10(N / r), with p sorted in decreasing order and normalised to sum 1: the average, over
    the weight, of log10(N / rank), minus the same for a uniform vector. 0 for a uniform vector; about log10(N / m) for a
    vector spread evenly over m nodes (log10(N / e) for a single node). Equivalently, up to a term of order log(N) / N,
    the mean over weight levels y in (0, 1) of log10(y / x(y)), x(y) being the fraction of nodes needed to collect y.
    """
    p = np.sort(_norm(p))[::-1]
    N = len(p)
    return float(np.sum((p - 1.0 / N) * np.log10(N / np.arange(1, N + 1))))


def half_weight_fraction(p) -> float:
    """N50 / N: the smallest fraction of nodes (heaviest first) holding at least half of the weight."""
    p = np.sort(_norm(p))[::-1]
    return (int(np.searchsorted(np.cumsum(p), 0.5)) + 1) / len(p)


def _cum_at(p_desc, fractions) -> np.ndarray:
    """Weight of the heaviest fraction x of the nodes, linearly interpolated between whole numbers of nodes."""
    N = len(p_desc)
    return np.interp(np.asarray(fractions) * N, np.arange(N + 1), np.r_[0.0, np.cumsum(p_desc)])


def _hub_stars(A, n_hubs: int):
    """The n_hubs largest hubs (by degree, ties by index) and their stars (hub + neighbours) as index arrays."""
    deg = _degrees(A)
    hubs = np.argsort(-deg, kind="stable")[:n_hubs]
    return hubs, [np.r_[h, A[[h]].indices] for h in hubs]


def _node_sets(A, n_hubs: int, f_max: float):
    """The node sets of lorenz_measures: the stars of the n_hubs largest hubs, the union (m, nodes) of as many of the
    largest stars as fit within f_max of the nodes, and the max K-core with its K."""
    N = A.shape[0]
    _, stars = _hub_stars(A, n_hubs)
    seen, m_ok = np.zeros(N, bool), 0
    for m, s in enumerate(stars, start=1):
        seen[s] = True
        if seen.sum() > f_max * N:
            break
        m_ok = m
    union = (m_ok, np.unique(np.concatenate(stars[:m_ok])) if m_ok else np.array([], int))
    core, core_k = max_kcore(A)
    return stars, union, core, core_k


def _lorenz_row(p, q, N, stars, union, core, f_max, curves):
    """Measures (and optionally curves) of one weight vector p against one reference q, for fixed node sets."""
    p_desc, q_desc = np.sort(p)[::-1], np.sort(q)[::-1]
    L, L_ref = concentration_L(p), concentration_L(q)
    xr, yr = lorenz_curve(p, q)
    row = dict(L=L, L_ref=L_ref, dL=L - L_ref, n50=half_weight_fraction(p), n50_ref=half_weight_fraction(q),
               rel_index=lorenz_index(xr, yr))
    excess = np.array([p[s].sum() - q[s].sum() for s in stars])
    size = np.array([len(s) / N for s in stars])
    row.update(f_hub=size[0], w_hub=p[stars[0]].sum(), dw_hub=excess[0])          # the largest hub's star
    row.update(w_node=p[stars[0][0]], dw_node=p[stars[0][0]] - q[stars[0][0]])    # the largest hub alone
    ok = size <= f_max
    if ok.any():                                                                  # best star among the small enough
        b = int(np.flatnonzero(ok)[np.argmax(excess[ok])])
        row.update(star_rank=b + 1, f_star=size[b], w_star=p[stars[b]].sum(), dw_star=excess[b])
    else:
        row.update(star_rank=0, f_star=np.nan, w_star=np.nan, dw_star=np.nan)
    m, nodes = union
    if m > 0:
        row.update(m_union=m, f_union=len(nodes) / N, w_union=p[nodes].sum(), dw_union=p[nodes].sum() - q[nodes].sum())
    else:
        row.update(m_union=0, f_union=np.nan, w_union=np.nan, dw_union=np.nan)
    row.update(f_core=len(core) / N, w_core=p[core].sum(), dw_core=p[core].sum() - q[core].sum())
    if not curves:
        return row, None
    cur = dict(y_lin=_cum_at(p_desc, LORENZ_X_LIN), y_log=_cum_at(p_desc, LORENZ_X_LOG),
               ref_lin=_cum_at(q_desc, LORENZ_X_LIN), ref_log=_cum_at(q_desc, LORENZ_X_LOG),
               y_rel=np.interp(LORENZ_X_LIN, xr, yr))
    return row, {k: v.astype(np.float32) for k, v in cur.items()}


def lorenz_measures(A, kappas, reference=None, weights=None, n_hubs: int = 20, f_max: float = 0.10,
                    curves: bool = False, side: str = "receivers"):
    """
    Lorenz-curve measures of the top eigenvector of D^{-kappa} A, for every kappa.

    p = squared right eigenvector (sum 1), computed unless given in weights (a sequence aligned with kappas). The reference
    q is the mean-field vector (reference=None) or reference[i], a weight vector for kappas[i] (e.g. the mean eigenvector of
    rewired graphs). Columns:
      kappa, N, core_k; L, L_ref, dL = L - L_ref; n50, n50_ref (N50 / N); rel_index (2 x area between the Lorenz curve
      of p relative to q and the bisector);
      for node sets S, f_S (fraction of nodes), w_S (weight of p) and dw_S = w_S - (weight of q):
        hub   = the largest hub and its neighbours (whatever its size); also w_node, dw_node for the hub alone;
        star  = the hub star with the largest dw among the n_hubs largest hubs whose star has <= f_max of the nodes
                (star_rank = its rank, 0 and NaN if none qualifies);
        union = the stars of the m largest hubs together, m (m_union) the largest number <= n_hubs keeping the union
                within f_max of the nodes (0 and NaN if even the largest star is too big);
        core  = the max K-core.
    With curves=True also returns a dict of float32 arrays, one row per kappa: y_lin / y_log = Lorenz curve of p at the node
    fractions LORENZ_X_LIN / LORENZ_X_LOG, ref_lin / ref_log the same for q, y_rel = cumulative share of p at cumulative
    shares LORENZ_X_LIN of q (nodes sorted by p / q).

    side='senders' measures the left eigenvector instead (sender_weights), against the mean-field senders l_i ~ d_i^2;
    weights and reference, when given, must then already be sender weights.
    """
    _check_side(side)
    A = _csr(A)
    deg = _degrees(A)
    N = len(deg)
    stars, union, core, core_k = _node_sets(A, n_hubs, f_max)
    rows, cur = [], {k: [] for k in _CURVE_KEYS}
    for i, kappa in enumerate(kappas):
        kappa = float(kappa)
        if weights is not None:
            p = _norm(weights[i])
        else:
            p = extreme_eigenpairs(A, kappa, ends=("top",))["top"][1]
            if side == "senders":
                p = sender_weights(deg, p, kappa)
        q = mean_field_weights(deg, kappa, side) if reference is None else _norm(reference[i])
        row, c = _lorenz_row(p, q, N, stars, union, core, f_max, curves)
        rows.append(dict(kappa=kappa, N=N, core_k=core_k, **row))
        if curves:
            for k in _CURVE_KEYS:
                cur[k].append(c[k])
    df = pd.DataFrame(rows)
    if not curves:
        return df
    return df, {k: np.stack(v) for k, v in cur.items()}


def classify_localisation(df: pd.DataFrame, dL_cut: float = 0.1, dw_cut: float = 0.1, f_max: float = 0.10) -> pd.Series:
    """
    One class per row of lorenz_measures output:
      'hub'              dL >= dL_cut and one star (<= f_max of the nodes) holds >= dw_cut of excess weight, at least as
                         much as the max K-core;
      'multi-hub'        dL >= dL_cut, no single star does, the union of the largest hubs' stars (<= f_max) does;
      'core'             dL >= dL_cut, neither of the above, the max K-core (<= f_max) holds >= dw_cut of excess weight;
      'below mean field' dL <= -dL_cut (the vector is less concentrated than the reference);
      'none'             otherwise (within dL_cut of the reference, or a weak excess on no set).
    NaN set measures (no qualifying set) never satisfy a condition.
    """
    above = df["dL"] >= dL_cut
    core_ok = (df["f_core"] <= f_max) & (df["dw_core"] >= dw_cut)
    core_dw = df["dw_core"].where(df["f_core"] <= f_max, -np.inf)
    hub = above & (df["f_star"] <= f_max) & (df["dw_star"] >= dw_cut) & (df["dw_star"] >= core_dw)
    multi = above & ~hub & (df["f_union"] <= f_max) & (df["dw_union"] >= dw_cut) & (df["dw_union"] >= core_dw)
    core = above & ~hub & ~multi & core_ok
    below = df["dL"] <= -dL_cut
    return pd.Series(np.select([hub, multi, core, below], list(LOCALISATION_CLASSES[:4]), "none"), index=df.index)


def _lorenz_scan_graph(n, gamma, rep, d_min, cutoff, seed) -> sp.csr_array:
    """The graph of one (cutoff, n, gamma, rep) of scan_lorenz; scan_hub_star regenerates the same graphs."""
    ss = np.random.SeedSequence([seed, int(round(gamma * 1000)), n, rep, d_min, 0 if cutoff == "none" else 1])
    d_max = None if cutoff == "none" else int(np.sqrt(n))
    return erased_configuration_adjacency(n, gamma, d_min=d_min, d_max=d_max, seed=np.random.default_rng(ss))


def _lorenz_scan_task(task):
    n, gamma, rep, d_min, cutoff, kappas, n_hubs, f_max, seed, side = task
    A = _lorenz_scan_graph(n, gamma, rep, d_min, cutoff, seed)
    df, cur = lorenz_measures(A, kappas, n_hubs=n_hubs, f_max=f_max, curves=True, side=side)
    df.insert(0, "rep", rep)
    df.insert(0, "gamma", gamma)
    df.insert(0, "n", n)
    df.insert(0, "cutoff", cutoff)
    return df, cur


def scan_lorenz(gammas, kappas, sizes, reps, d_min: int = 3, cutoffs=("sqrt", "none"), n_hubs: int = 20,
                f_max: float = 0.10, n_jobs: int | None = None, seed: int = 0, progress: bool = True,
                side: str = "receivers"):
    """
    lorenz_measures (mean-field reference, with curves; side as there) on erased configuration graphs: for every cutoff ('sqrt': d_max =
    sqrt(n); 'none': d_max = n - 1), size n, gamma and replicate, one graph shared by all kappas. reps is an int or a
    dict {n: reps}. Runs in n_jobs processes (default: all CPUs but two), largest graphs first. Returns (df, curves): one
    row of df per (cutoff, n, gamma, rep, kappa), plus a 'cls' column (classify_localisation with default cutoffs), and
    curve arrays whose i-th row belongs to the i-th row of df.
    """
    _check_side(side)
    for c in cutoffs:
        if c not in ("none", "sqrt"):
            raise ValueError("cutoffs must be 'none' or 'sqrt'.")
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    reps_of = (lambda n: reps[n]) if isinstance(reps, dict) else (lambda n: reps)
    kappas = [float(k) for k in kappas]
    tasks = [(c, int(n), float(g), r) for n in sorted(sizes, reverse=True) for c in cutoffs for g in gammas
             for r in range(reps_of(n))]
    tasks = [(n, g, r, d_min, c, kappas, n_hubs, f_max, seed, side) for c, n, g, r in tasks]
    out = _run_parallel(_lorenz_scan_task, tasks, n_jobs, progress, label="[lorenz scan] ")
    df = pd.concat([o[0] for o in out], ignore_index=True)
    cur = {k: np.concatenate([o[1][k] for o in out]) for k in _CURVE_KEYS}
    order = df.sort_values(["cutoff", "n", "gamma", "rep", "kappa"]).index.to_numpy()
    df = df.loc[order].reset_index(drop=True)
    df["cls"] = classify_localisation(df, f_max=f_max)
    return df, {k: v[order] for k, v in cur.items()}


def summarise_lorenz(df: pd.DataFrame, dL_cut: float = 0.1, dw_cut: float = 0.1, f_max: float = 0.10) -> pd.DataFrame:
    """
    One row per (cutoff, n, gamma, kappa) of a scan_lorenz table: graphs, means of L, L_ref, dL, the weights and excess
    weights, the share of graphs in each class (classify_localisation with the given cutoffs), and 'cls', the class of the
    majority of graphs ('none' if no class reaches half).
    """
    d = df.assign(cls=classify_localisation(df, dL_cut, dw_cut, f_max))
    keys = ["cutoff", "n", "gamma", "kappa"]
    num = ["N", "L", "L_ref", "dL", "w_hub", "w_star", "w_union", "w_core", "dw_hub", "dw_star", "dw_union", "dw_core",
           "f_hub", "f_union", "f_core", "w_node", "dw_node"]
    out = d.groupby(keys)[[c for c in num if c in d]].mean()        # tables made before a measure existed lack it
    out.insert(0, "graphs", d.groupby(keys).size())
    shares = pd.crosstab([d[k] for k in keys], d["cls"], normalize="index")
    for c in LOCALISATION_CLASSES:
        out[f"share_{c}"] = shares[c] if c in shares else 0.0
    top = out[[f"share_{c}" for c in LOCALISATION_CLASSES[:4]]]
    out["cls"] = np.where(top.max(axis=1) >= 0.5, top.idxmax(axis=1).str[len("share_"):], "none")
    return out.reset_index()


def _real_task(task):
    A, rep, kappas, swaps, seed = task
    N = A.shape[0]
    if rep < 0:
        G, idx = A, np.arange(N)
    else:
        G, idx = rewire_degree_preserving(A, swaps_per_edge=swaps, return_index=True,
                                          seed=np.random.default_rng(np.random.SeedSequence([seed, rep])))
    P = np.zeros((len(kappas), N))
    for i, kappa in enumerate(kappas):
        P[i, idx] = extreme_eigenpairs(G, float(kappa), ends=("top",))["top"][1]
    return rep, P


def real_graph_lorenz(A, kappas, reps: int = 20, swaps_per_edge: float = 10, n_hubs: int = 20, f_max: float = 0.10,
                      n_jobs: int | None = None, seed: int = 0, progress: bool = False, side: str = "receivers") -> dict:
    """
    side='senders': everything below for the left eigenvector (sender_weights; mean-field reference l_i ~ d_i^2).

    Lorenz-curve measures of a real graph against two references: the mean-field vector and the node-wise mean of the
    top eigenvector over `reps` degree-preserving rewirings of A (Maslov-Sneppen, swaps_per_edge accepted swaps per edge;
    every node keeps its degree, so the rewired eigenvectors can be averaged node by node; a node dropped from the largest
    component of a rewired graph gets weight 0 there). Returns a dict:
      'measures': lorenz_measures rows with a 'reference' column ('mean field' or 'rewired') and the class 'cls';
      'curves': {reference: curve arrays, one row per kappa};
      'rewired_L': L of each rewired graph's own eigenvector (columns rep, kappa, L): the spread of the null;
      'rewired_curves': Lorenz curve of each rewired graph's own eigenvector at the node fractions LORENZ_X_LOG,
                        float32 array (rep, kappa, point);
      'rewired_sets': weight that each rewired eigenvector puts on the real graph's node sets: 'stars' (rep, kappa, hub
                      rank - 1, for the n_hubs largest hubs of the real graph), 'union' and 'core' (rep, kappa).
    """
    A = _csr(A)
    kappas = [float(k) for k in kappas]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    tasks = [(A, r, kappas, swaps_per_edge, seed) for r in range(-1, reps)]
    out = dict(_run_parallel(_real_task, tasks, n_jobs, progress, label="[rewiring] "))
    _check_side(side)
    P_real = out[-1]
    P_rw = np.stack([out[r] for r in range(reps)])                              # rep, kappa, node
    if side == "senders":                                                       # rewiring keeps every degree
        deg = _degrees(A)
        P_real = np.stack([sender_weights(deg, P_real[i], k) for i, k in enumerate(kappas)])
        P_rw = np.stack([[sender_weights(deg, P_rw[r, i], k) for i, k in enumerate(kappas)] for r in range(reps)])
    q_rw = P_rw.mean(axis=0)
    frames, curves = [], {}
    for name, ref in (("mean field", None), ("rewired", q_rw)):
        df, cur = lorenz_measures(A, kappas, reference=ref, weights=P_real, n_hubs=n_hubs, f_max=f_max, curves=True,
                                  side=side)
        df.insert(0, "reference", name)
        frames.append(df)
        curves[name] = cur
    measures = pd.concat(frames, ignore_index=True)
    measures["cls"] = classify_localisation(measures, f_max=f_max)
    rewired_L = pd.DataFrame([dict(rep=r, kappa=k, L=concentration_L(P_rw[r, i]))
                              for r in range(reps) for i, k in enumerate(kappas)])
    rewired_curves = np.stack([[_cum_at(np.sort(P_rw[r, i])[::-1], LORENZ_X_LOG) for i in range(len(kappas))]
                               for r in range(reps)]).astype(np.float32)
    stars, union, core, _ = _node_sets(A, n_hubs, f_max)
    rewired_sets = dict(stars=np.stack([P_rw[:, :, s].sum(axis=2) for s in stars], axis=2),
                        union=P_rw[:, :, union[1]].sum(axis=2), core=P_rw[:, :, core].sum(axis=2))
    return dict(measures=measures, curves=curves, rewired_L=rewired_L, rewired_curves=rewired_curves,
                rewired_sets=rewired_sets)


# ------------------------------------------------------------------- analytic hub / bulk prediction (no graphs needed)
_EXACT_TERMS = 200          # power sums: exact over the first terms, midpoint integral beyond


def _power_sum(s, a: float, b: float) -> np.ndarray:
    """
    sum_{d=a}^{b} d^{-s} over the integers a <= d <= b (a, b >= 1, may be huge, up to ~1e300), for an array of exponents
    s: exact over the first _EXACT_TERMS integers, then the midpoint integral of x^{-s} from m - 1/2 to b + 1/2 with the
    first Euler-Maclaurin correction (m the first integer of that part; relative error below 1e-11 for |s| <= 4).
    """
    s = np.atleast_1d(np.asarray(s, float))
    lo, hi = int(np.ceil(a)), float(np.floor(b))
    out = np.zeros_like(s)
    if hi < lo:
        return out
    top = int(min(hi, lo + _EXACT_TERMS - 1))
    k = np.arange(lo, top + 1, dtype=float)
    out += (k[None, :] ** -s[:, None]).sum(axis=1)
    if hi > top:
        x0, x1, e = top + 0.5, hi + 0.5, 1.0 - s
        near = np.abs(e) < 1e-9
        safe = np.where(near, 1.0, e)
        out += np.where(near, np.log(x1 / x0), (x1 ** safe - x0 ** safe) / safe)
        out += s * (x1 ** (-s - 1.0) - x0 ** (-s - 1.0)) / 24.0         # Euler-Maclaurin: -(f'(x1) - f'(x0)) / 24
    return out


def typical_max_degree(gamma: float, n: float, d_min: int = 3, cutoff: str = "sqrt") -> float:
    """
    The typical largest of n degrees drawn from P(d) ~ d^-gamma on {d_min, ..., cap}, cap = sqrt(n) ('sqrt') or n - 1
    ('none'): the largest d with n P(D >= d) >= 1 (cap if n P(D = cap) >= 1). n may be far beyond any graph (1e80).
    """
    if cutoff not in ("none", "sqrt"):
        raise ValueError("cutoff must be 'none' or 'sqrt'.")
    cap = float(np.floor(np.sqrt(n))) if cutoff == "sqrt" else float(n) - 1.0
    z = _power_sum(gamma, d_min, cap)[0]
    tail = lambda d: n * _power_sum(gamma, d, cap)[0] / z                # n P(D >= d)
    if tail(cap) >= 1.0:
        return cap
    lo, hi = float(d_min), cap                                          # tail(lo) = n >= 1 > tail(hi)
    for _ in range(2000):                                               # bisection in log d, then in d
        mid = np.floor(np.sqrt(lo * hi) if hi > 2.0 * lo else (lo + hi) / 2.0)
        if not lo < mid < hi:                                           # adjacent integers (or floats, beyond 2^53)
            break
        lo, hi = (mid, hi) if tail(mid) >= 1.0 else (lo, mid)
    return lo


def hub_bulk_prediction(gammas, kappas, sizes, cutoff: str = "sqrt", d_min: int = 3) -> pd.DataFrame:
    """
    Analytic (mean-field) estimates of the two candidates for the top eigenvalue of S_kappa = D^{-kappa/2} A D^{-kappa/2}
    on an uncorrelated graph with power-law degrees P(d) ~ d^-gamma, d_min <= d <= d_max, without generating any graph:
      star: the largest hub's star, sqrt(sum_j (d_max d_j)^-kappa) with the d_j drawn as neighbours (probability ~ d),
            = sqrt(d_max^(1 - kappa) <d^(1 - kappa)> / <d>);
      bulk: the collective (rank-one) mode, <d^(2 - kappa)> / <d>.
    d_max is typical_max_degree (the sample's largest degree, so the moments are those of one graph, not of the ensemble
    up to n - 1), and the moments are over {d_min, ..., d_max}. The hub wins when log_ratio = ln(star / bulk) > 0.

    Comparing the growth with d_max (star ~ d_max^((1 - kappa)/2); bulk bounded for gamma > 3 - kappa, else
    ~ d_max^(3 - kappa - gamma)) gives the large-n boundary gamma = (5 - kappa)/2 for kappa < 1, approached slowly
    (log n); near kappa = 1 the star's advantage vanishes and the crossing kappa tends to 1 only like 1 / log n. Mean
    field ignores the degree correlations of real or erased graphs; at finite size it overestimates the bulk when hubs
    exceed the structural cutoff (no cutoff, gamma < 3).

    Returns one row per (n, gamma, kappa): n, gamma, kappa, d_max, star, bulk, log_ratio. sizes may be floats (1e80).
    """
    kappas = np.asarray(kappas, float)
    rows = []
    for n in sizes:
        for g in np.asarray(gammas, float):
            dm = typical_max_degree(g, n, d_min, cutoff)
            m1 = _power_sum(g - 1.0, d_min, dm)[0]
            star = np.sqrt(dm ** (1.0 - kappas) * _power_sum(g - 1.0 + kappas, d_min, dm) / m1)
            bulk = _power_sum(g - 2.0 + kappas, d_min, dm) / m1
            rows.append(pd.DataFrame({"n": float(n), "gamma": g, "kappa": kappas, "d_max": dm, "star": star,
                                      "bulk": bulk, "log_ratio": np.log(star / bulk)}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------- two-mode (hub + bulk) prediction
def _two_mode(d_max: float, n: float, moment, kappas) -> dict:
    """
    The largest hub's star and the mean-field bulk mode of S_kappa = D^{-kappa/2} A D^{-kappa/2} treated as two coupled
    modes. moment(e) returns the degree moments <d^e> for an array of exponents e; d_max is the hub's degree, n the number
    of nodes. Returns arrays over kappas (see hub_bulk_two_mode for the columns and the derivation).
    """
    kap = np.atleast_1d(np.asarray(kappas, float))
    m1 = moment(np.array([1.0]))[0]
    m_2k, m_22k = moment(2.0 - kap), moment(2.0 - 2.0 * kap)
    star_sq = d_max ** (1.0 - kap) * moment(1.0 - kap) / m1                  # bare star: H^(1-kappa) mu
    star2_sq = star_sq + (m_22k - moment(1.0 - 2.0 * kap)) / m1              # + second neighbours: nu
    bulk = m_2k / m1
    beta = np.minimum(d_max ** (2.0 - kap) / (n * m1), bulk)                # the hub's own share of the bulk eigenvalue
    rest = bulk - beta                                                      # bulk eigenvalue of the graph without the hub
    coupling = bulk * beta                                                  # g^2, g = hub row . bulk vector
    # top root of (x^2 - star2_sq)(x - rest) = coupling rest, as the largest eigenvalue of the companion matrix; it is
    # real and at least max(star2, rest) (the cubic is -coupling rest <= 0 there and increases beyond)
    comp = np.zeros((len(kap), 3, 3))
    comp[:, 1, 0] = comp[:, 2, 1] = 1.0
    comp[:, 0, 2], comp[:, 1, 2], comp[:, 2, 2] = -(star2_sq * rest - coupling * rest), star2_sq, rest
    top = np.linalg.eigvals(comp).real.max(axis=1)
    # weight sum v_i^2 = sum d_i^-kappa u_i^2 of the two parts of the eigenvector, per unit u_hub^2
    p_star = d_max ** -kap + d_max ** (1.0 - kap) * (moment(1.0 - 2.0 * kap) / m1) / top ** 2
    # top - rest, from the cubic itself where the direct difference cancels (deep in the bulk regime, huge n)
    gap_star, gap_bulk = top ** 2 - star2_sq, top - rest
    by_cubic = gap_star >= gap_bulk * top
    gap_bulk = np.where(by_cubic, coupling * rest / np.where(by_cubic, gap_star, 1.0), gap_bulk)
    p_bulk = coupling / gap_bulk ** 2 * m_22k / m_2k
    share = p_star / (p_star + p_bulk)
    w_mf = np.minimum((d_max ** (2.0 - 2.0 * kap) + d_max * moment(3.0 - 2.0 * kap) / m1) / (n * m_22k), 1.0)
    return dict(kappa=kap, d_max=float(d_max), star=np.sqrt(star_sq), star2=np.sqrt(star2_sq), bulk=bulk, top=top,
                share=share, w_mf=w_mf, dw=share * (1.0 - w_mf))


def hub_bulk_two_mode(gammas, kappas, sizes, cutoff: str = "sqrt", d_min: int = 3) -> pd.DataFrame:
    """
    Analytic prediction of the top eigenvalue of S_kappa = D^{-kappa/2} A D^{-kappa/2} and of the weight of its
    eigenvector on the largest hub's star, on an uncorrelated graph with power-law degrees P(d) ~ d^-gamma, without
    generating any graph. H = d_max is the hub's degree. It refines hub_bulk_prediction (which only compares two
    eigenvalues) in two ways.

    1. Second neighbours. On a tree, eliminating the hub's second neighbours from the eigenvalue equations gives
       lambda^2 = H^-kappa sum_j d_j^-kappa / (1 - sigma_j / lambda^2), sigma_j = d_j^-kappa sum_l d_l^-kappa the squared
       star eigenvalue of neighbour j alone. To first order (neighbours and their neighbours drawn in proportion to their
       degree) this adds a constant to the bare star: star2^2 = H^(1-kappa) mu + nu, with mu = <d^(1-kappa)> / <d> and
       nu = (<d^(2-2 kappa)> - <d^(1-2 kappa)>) / <d>. At kappa = 0, nu is the branching ratio.
    2. Coupling to the bulk. Eliminating every node but the hub is exact: lambda = s' (lambda - S_rest)^-1 s, s the hub's
       row and S_rest the matrix without the hub. Short tree paths give star2^2 / lambda; the long paths are carried by
       the top (mean-field) mode of S_rest, with eigenvalue rest = bulk - beta and squared coupling g^2 = bulk beta,
       beta = H^(2-kappa) / (n <d>) being the hub's own share of bulk = <d^(2-kappa)> / <d>. Together,
           (lambda^2 - star2^2) (lambda - rest) = bulk beta rest,
       whose top root is above both star2 and rest (the two modes repel). The same elimination gives the eigenvector: a
       part on the hub's star and a part along the bulk vector with amplitude g u_hub / (lambda - rest).

    Returns one row per (n, gamma, kappa): n, gamma, kappa, d_max, star, star2, bulk, top (the two-mode top eigenvalue),
    share (the star part's share of sum v_i^2, v the right eigenvector of D^-kappa A), w_mf (the mean-field weight of the
    hub and its neighbours) and dw = share (1 - w_mf), the predicted excess weight of the hub's star over mean field,
    comparable with dw_hub / dw_star of lorenz_measures. The hub class of classify_localisation needs dw >= 0.1.

    One hub against the bulk: where several hubs of almost equal degree share the mode (multi-hub cells, mostly under the
    sqrt cutoff) dw is overestimated, and it inherits the limits of mean field (no cutoff, gamma < 3). Tree-likeness
    needs H^(3/2) q << n <d>, q the branching ratio; the links among the hub's neighbours enter only through the bulk
    coupling. sizes may be floats far beyond any graph.
    """
    rows = []
    for n in sizes:
        for g in np.asarray(gammas, float):
            dm = typical_max_degree(g, n, d_min, cutoff)
            z = _power_sum(g, d_min, dm)[0]
            out = _two_mode(dm, float(n), lambda e: _power_sum(g - np.asarray(e, float), d_min, dm) / z, kappas)
            rows.append(pd.DataFrame({"n": float(n), "gamma": g, **out}))
    cols = ["n", "gamma", "kappa", "d_max", "star", "star2", "bulk", "top", "share", "w_mf", "dw"]
    return pd.concat(rows, ignore_index=True)[cols]


def two_mode_from_degrees(degrees, kappas) -> pd.DataFrame:
    """
    The two-mode prediction of hub_bulk_two_mode from an observed degree sequence instead of a power law: the moments are
    those of the sequence and the hub is its largest degree. One row per kappa: kappa, d_max, star, star2, bulk, top,
    share, w_mf, dw. Same assumptions (uncorrelated, locally tree-like, one dominant hub), so on clustered real graphs it
    is a reference, not an estimate.
    """
    d = np.asarray(degrees, float).ravel()
    if d.size < 2 or d.min() < 1:
        raise ValueError("degrees must hold at least two positive degrees.")
    moment = lambda e: (d[None, :] ** np.asarray(e, float)[:, None]).mean(axis=1)
    return pd.DataFrame(_two_mode(d.max(), float(d.size), moment, kappas))


# ------------------------------------------------- prediction from the degrees with simple-graph link probabilities
_RESONANCE_FLOOR = 0.02     # smallest allowed lam^2 - v_j, as a share of lam^2, in a neighbour's propagator


def link_probabilities(degrees, tol: float = 1e-11, max_iter: int = 20_000):
    """
    Link probabilities of the maximum-entropy simple graph with the given expected degrees (Park & Newman 2003):
    p_ij = x_i x_j / (1 + x_i x_j), with x fixed by sum_{j != i} p_ij = d_i. Nodes of equal degree share their x, so the
    problem is solved over the distinct degrees. For d_i d_j << sum(d) it reduces to the mean field d_i d_j / sum(d);
    unlike it, it never exceeds 1.

    Returns (d, n, P): the distinct degrees in increasing order, the number of nodes of each, and P[a, b], the probability
    of a link between a node of degree d[a] and a node of degree d[b].
    """
    deg = np.asarray(degrees, float).ravel()
    if deg.size < 2 or deg.min() < 1 or deg.max() > deg.size - 1:
        raise ValueError("degrees must hold at least two degrees between 1 and N - 1.")
    d, n = np.unique(deg, return_counts=True)
    n = n.astype(float)
    x = d / np.sqrt((d * n).sum())
    for _ in range(max_iter):
        ratio = x[None, :] / (1.0 + x[:, None] * x[None, :])                 # p_ab / x_a
        new = d / (ratio @ n - np.diag(ratio))                               # self-pairs excluded
        done = np.max(np.abs(new - x) / x) < tol
        x = new if done else 0.5 * (x + new)
        if done:
            break
    else:
        raise RuntimeError("link_probabilities did not converge.")
    xx = x[:, None] * x[None, :]
    return d, n, xx / (1.0 + xx)


def _top_real_eigenpair(R, v0=None):
    """Largest real eigenvalue of a (non-symmetric, entrywise mostly positive) matrix and its eigenvector, taken >= 0."""
    if R.shape[0] > 400:
        try:
            ev, vec = eigs(R, k=1, which="LR", v0=v0, tol=1e-10)
            return ev[0].real, np.abs(vec[:, 0].real)
        except ArpackNoConvergence:
            pass
    ev, vec = np.linalg.eig(R)
    i = ev.real.argmax()
    return ev[i].real, np.abs(vec[:, i].real)


def _hub_star_one(d, n, P, kappa: float) -> dict:
    """hub_star_from_degrees for one kappa, given the degree classes and their link probabilities."""
    h2 = d ** (-kappa)
    h = np.sqrt(h2)
    S = h[:, None] * P * h[None, :]                       # mean of S_kappa between classes
    B = P * (1.0 - P)                                     # variance of a link
    V = B @ n
    E = h2[:, None] * B * h2[None, :]                     # variance of an entry of S_kappa
    v = E @ n                                             # v_j: summed over the links of one node
    k = len(d) - 1                                        # the hub: the largest degree

    def matrix(lam):
        gap = lam ** 2 - v[None, :] + E
        G = lam / np.maximum(gap, _RESONANCE_FLOOR * lam ** 2)      # G[a, b]: a class-b node, its link to a removed
        back = (E * G) @ n                                          # walks i -> j -> i
        C = ((h[:, None] * B * G * h2[None, :]) * (n / V)[None, :]) @ (B * h[None, :])   # i -> j -> k, fixed degrees
        R = S * n[None, :] - np.diag(np.diag(S)) + np.diag(back) - C * n[None, :]
        return R, G, bool((gap < _RESONANCE_FLOOR * lam ** 2).any())

    lam = 1.05 * max(_top_real_eigenpair(S * n[None, :])[0], np.sqrt(v.max()))
    u = None
    for _ in range(400):
        R, G, clipped = matrix(lam)
        ev, u = _top_real_eigenpair(R, u)
        if abs(ev - lam) < 1e-9 * lam:
            break
        lam = 0.5 * (lam + ev)
    c = h * u
    Sc = B @ (n * c)
    Gn = lam / np.maximum(lam ** 2 - v, _RESONANCE_FLOOR * lam ** 2)          # propagator with no link removed
    var = np.zeros(len(d))
    for _ in range(4):                                    # spread of u within a class, fed by its neighbours' second moments
        var = h2 * Gn ** 2 * np.maximum(B @ (n * (c ** 2 + h2 * var)) - Sc ** 2 / V, 0.0)
    g = c[k] - Sc / V                                     # the hub's amplitude against a node's other neighbours
    mu = u + (1.0 - P[:, k]) * h * G[k, :] * g            # mean amplitude of a node, given that it is linked to the hub
    cvar = np.maximum(var - h2 * Gn ** 2 * B[:, k] * g ** 2, 0.0)
    m = n.copy()
    m[k] -= 1.0
    out = dict(kappa=float(kappa), d_max=float(d[k]), top=lam)
    # weight of a node: v^2 = d^-kappa u^2 for the receivers, w^2 = d^kappa u^2 for the senders (w = D^kappa v)
    for tag, per_u2, e in (("", h2, 2.0 - 2.0 * kappa), ("_send", d ** kappa, 2.0)):
        total = (n * per_u2 * (u ** 2 + var)).sum()
        w_hub = per_u2[k] * (u[k] ** 2 + var[k]) / total
        w_star = w_hub + (m * P[:, k] * per_u2 * (mu ** 2 + cvar)).sum() / total
        w_mf = (d[k] ** e + (m * P[:, k] * d ** e).sum()) / (n * d ** e).sum()
        out.update({f"w_hub{tag}": w_hub, f"w_star{tag}": w_star, f"w_mf{tag}": w_mf, f"dw{tag}": w_star - w_mf})
    out["clipped"] = clipped
    return out


def hub_star_from_degrees(degrees, kappas) -> pd.DataFrame:
    """
    Prediction, from a degree sequence alone, of the top eigenvalue of S_kappa = D^{-kappa/2} A D^{-kappa/2} and of the
    weight of the largest hub's star (the hub and its neighbours) in the top eigenvector of D^{-kappa} A.

    The graph is replaced by the simple-graph ensemble of link_probabilities. S_kappa is split into its mean and a
    fluctuation, and the fluctuation is kept to second order: for the mean amplitude u_a of the nodes of each degree,

        lam u = S_mean u + (V(lam) - C(lam)) u,

    V the return walks i -> j -> i through the variance of a link, C the walks i -> j -> k through the covariance of two
    links of j (negative: the degree of j is fixed; with it the row-stochastic case kappa = 1 gives lam = 1 exactly).
    Both carry the propagator of j with its own return walks, lam / (lam^2 - v_j) (second neighbours of i). The star
    weight then uses the mean amplitude of a node given that it is linked to the hub. Heuristic: no degree correlations
    beyond those forced by the degrees, no clustering, and only the largest hub's star is followed (with several hubs of
    similar size it does not say which one wins).

    Columns, one row per kappa: kappa, d_max, top (eigenvalue); for the receivers (right eigenvector, v_i^2) w_hub
    (weight of the hub alone), w_star, w_mf (weight of the same expected star under the mean-field vector
    p_i ~ d_i^{2(1 - kappa)}) and dw = w_star - w_mf (the prediction of dw_hub in lorenz_measures); the same four for the
    senders (left eigenvector, w_i^2 = d_i^{2 kappa} v_i^2; mean field l_i ~ d_i^2) as w_hub_send, w_star_send, w_mf_send,
    dw_send (the prediction of dw_hub in lorenz_measures(side='senders')); and clipped (True if a propagator hit its
    floor: another hub nearly resonant).
    """
    d, n, P = link_probabilities(degrees)
    return pd.DataFrame([_hub_star_one(d, n, P, float(kap)) for kap in np.atleast_1d(np.asarray(kappas, float))])


def _hub_star_scan_task(task) -> pd.DataFrame:
    n, gamma, rep, d_min, cutoff, kappas, seed = task
    deg = _degrees(_lorenz_scan_graph(n, gamma, rep, d_min, cutoff, seed))
    df = hub_star_from_degrees(deg, kappas)
    df.insert(0, "N", len(deg))
    df.insert(0, "rep", rep)
    df.insert(0, "gamma", gamma)
    df.insert(0, "n", n)
    df.insert(0, "cutoff", cutoff)
    return df


def scan_hub_star(gammas, kappas, sizes, reps, d_min: int = 3, cutoffs=("sqrt", "none"), n_jobs: int | None = None,
                  seed: int = 0, progress: bool = True) -> pd.DataFrame:
    """
    hub_star_from_degrees on the degree sequence of every graph of scan_lorenz called with the same gammas, sizes, reps,
    d_min, cutoffs and seed (the graphs are regenerated from the same seeds; only their degrees are used). One row per
    (cutoff, n, gamma, rep, kappa), sorted like the table of scan_lorenz, with N and the columns of hub_star_from_degrees:
    dw is the prediction of dw_hub there.
    """
    for c in cutoffs:
        if c not in ("none", "sqrt"):
            raise ValueError("cutoffs must be 'none' or 'sqrt'.")
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    reps_of = (lambda n: reps[n]) if isinstance(reps, dict) else (lambda n: reps)
    kappas = [float(k) for k in kappas]
    tasks = [(int(n), float(g), r, d_min, c, kappas, seed) for n in sorted(sizes, reverse=True) for c in cutoffs
             for g in gammas for r in range(reps_of(n))]
    out = _run_parallel(_hub_star_scan_task, tasks, n_jobs, progress, label="[hub star scan] ")
    return pd.concat(out, ignore_index=True).sort_values(["cutoff", "n", "gamma", "rep", "kappa"]).reset_index(drop=True)
