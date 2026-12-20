import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from gnar.localisation import (adjacency_from_edges, erased_configuration_adjacency, extreme_eigenpairs,
                               largest_component, leading_end, localisation_measures, max_kcore,
                               phi_extreme_eigenvalues, reference_graphs_measures, rewire_degree_preserving,
                               scan_powerlaw, summarise_scan)
import gnar.localisation as loc


def _adj(G):
    return sp.csr_array(nx.to_scipy_sparse_array(G, format="csr"), dtype=float)


def _deg(A):
    return np.asarray(A.sum(axis=1)).ravel()


def test_adjacency_from_edges_erases_loops_and_repeats():
    A = adjacency_from_edges([0, 0, 1, 2, 2], [1, 1, 0, 2, 3], 4)
    np.testing.assert_array_equal(A.toarray(), [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])


def test_erased_configuration_adjacency_is_simple_connected_and_reproducible():
    A = erased_configuration_adjacency(3000, 2.5, d_min=3, seed=1)
    assert (A != A.T).nnz == 0 and A.diagonal().sum() == 0 and set(np.unique(A.data)) == {1.0}
    assert largest_component(A)[0].shape == A.shape
    assert A.shape[0] > 2900 and np.median(_deg(A)) >= 3
    B = erased_configuration_adjacency(3000, 2.5, d_min=3, seed=1)
    assert (A != B).nnz == 0
    C = erased_configuration_adjacency(3000, 2.5, d_min=3, d_max=int(np.sqrt(3000)), seed=1)
    assert _deg(C).max() <= int(np.sqrt(3000))


def test_max_kcore_finds_clique():
    G = nx.complete_graph(6)
    nx.add_path(G, [5, 6, 7, 8])               # a tail of degree <= 2 attached to the clique
    G.add_edge(8, 0)
    nodes, k = max_kcore(_adj(G))
    assert k == 5 and set(nodes) == set(range(6))
    assert k == max(nx.core_number(G).values())


def test_max_kcore_matches_networkx_on_random_graph():
    A = erased_configuration_adjacency(2000, 2.3, d_min=2, seed=3)
    nodes, k = max_kcore(A)
    core = nx.core_number(nx.from_scipy_sparse_array(A))
    assert k == max(core.values())
    assert set(nodes) == {i for i, c in core.items() if c == k}


def test_rewiring_preserves_degrees_and_changes_edges():
    A = erased_configuration_adjacency(2000, 2.5, d_min=3, seed=2)
    B = rewire_degree_preserving(A, swaps_per_edge=5, seed=0)
    if B.shape == A.shape:
        np.testing.assert_array_equal(np.sort(_deg(A)), np.sort(_deg(B)))
        assert A.multiply(B).sum() / A.sum() < 0.3
    assert (B != B.T).nnz == 0 and B.diagonal().sum() == 0 and set(np.unique(B.data)) == {1.0}


def _dense_reference(A, kappa):
    d = _deg(A)
    W = np.diag(d ** -kappa) @ A.toarray()
    w, V = np.linalg.eig(W)
    out = {}
    for end, i in (("top", np.argmax(w.real)), ("bottom", np.argmin(w.real))):
        v = np.abs(V[:, i].real) ** 2
        out[end] = (w[i].real, v / v.sum())
    return out


@pytest.mark.parametrize("kappa", [0.0, 0.4, 1.0])
def test_extreme_eigenpairs_dense_and_sparse_match_direct_eigendecomposition(kappa, monkeypatch):
    A = erased_configuration_adjacency(400, 2.4, d_min=2, seed=5)
    ref = _dense_reference(A, kappa)
    for dense_max in (10_000, 10):                       # dense route, then forced ARPACK route
        monkeypatch.setattr(loc, "DENSE_MAX_N", dense_max)
        got = extreme_eigenpairs(A, kappa)
        for end in ("top", "bottom"):
            assert got[end][0] == pytest.approx(ref[end][0], rel=1e-7)
            np.testing.assert_allclose(got[end][1], ref[end][1], atol=1e-7)


def test_kappa_one_top_is_uniform_with_rho_one():
    A = erased_configuration_adjacency(500, 2.2, d_min=2, seed=0)
    s, v2 = extreme_eigenpairs(A, 1.0, ends=("top",))["top"]
    assert s == 1.0
    np.testing.assert_allclose(v2, 1 / A.shape[0])


def test_measures_on_a_star():
    A = _adj(nx.star_graph(9))                          # hub of degree 9, ten nodes, bipartite
    m = localisation_measures(A, [0.0, 0.5], ends=("top", "bottom")).set_index(["kappa", "end"])
    for kappa in (0.0, 0.5):
        top, bot = m.loc[(kappa, "top")], m.loc[(kappa, "bottom")]
        assert top["eigenvalue"] == pytest.approx(9 ** ((1 - kappa) / 2))     # sqrt(q^-k * q * 1)
        assert bot["eigenvalue"] == pytest.approx(-top["eigenvalue"])
        assert top["r_star"] == pytest.approx(1.0) and bot["r_star"] == pytest.approx(1.0)
        assert top["w_star"] == pytest.approx(1.0) and top["f_star"] == pytest.approx(1.0)
    v_hub = m.loc[(0.0, "top"), "ipr"]
    assert v_hub == pytest.approx(0.5 ** 2 + 9 * (0.5 / 9) ** 2)               # half the weight on the hub


def test_phi_ends_and_leading_end():
    top, bottom = phi_extreme_eigenvalues(0.3, 0.6, -0.5)
    assert top == pytest.approx(0.9) and bottom == pytest.approx(0.0)
    assert leading_end(0.3, 0.6, -0.97) == "top"                # alpha >= 0, b > 0: always the top
    assert leading_end(0.0, 0.6, -1.0) == "top"                 # tie on a bipartite graph goes to the top
    assert leading_end(-0.6, 0.3, -0.5) == "bottom"             # 2|alpha| > b (1 - |s_min| / rho)
    assert leading_end(-0.05, 0.6, -0.5) == "top"
    assert leading_end(0.3, -0.6, -0.9) == "bottom"             # b < 0: 0.3 + 0.54 = 0.84 > |0.3 - 0.6|
    np.testing.assert_array_equal(leading_end(np.array([0.3, -0.6]), np.array([0.6, 0.3]), -0.5), ["top", "bottom"])


def test_scan_and_summary_small():
    df = scan_powerlaw([2.5, 3.5], [0.0, 1.0], sizes=[300, 1000, 3000], reps=2, d_min=3, n_jobs=1, progress=False)
    assert len(df) == 2 * 3 * 2 * 2 * 2
    s = summarise_scan(df, n_fit_min=300)
    assert len(s) == 2 * 2 * 2
    top1 = s[(s["end"] == "top") & (s["kappa"] == 1.0)]
    np.testing.assert_allclose(top1["tau"], 1.0, atol=0.02)    # uniform eigenvector: IPR = 1/N exactly
    np.testing.assert_allclose(top1["ratio"], 1.0)
    assert (s.loc[s["end"] == "bottom", "ratio"] < 0).all()
    hub = s[(s["end"] == "top") & (s["kappa"] == 0.0) & (s["gamma"] == 3.5)]
    assert float(hub["tau"].iloc[0]) < 0.5                     # hub regime: stays localised


def test_scan_parallel_matches_serial():
    kw = dict(gammas=[2.5], kappas=[0.0, 0.5], sizes=[500], reps=2, d_min=3, progress=False)
    a = scan_powerlaw(n_jobs=1, **kw)
    b = scan_powerlaw(n_jobs=2, **kw)
    np.testing.assert_allclose(a["ipr"].to_numpy(), b["ipr"].to_numpy())


def test_reference_graphs_measures_small():
    A = erased_configuration_adjacency(400, 2.5, d_min=2, seed=7)
    df = reference_graphs_measures(A, [0.0, 1.0], gamma=2.5, reps=2, swaps_per_edge=2, n_jobs=1)
    assert set(df["model"]) == {"real", "rewired", "powerlaw"}
    assert len(df) == (1 + 2 + 2) * 2 * 2
    real = df[df["model"] == "real"]
    assert (real["N"] == A.shape[0]).all()


# ------------------------------------------------------------------------------------------------- Lorenz measures
from gnar.localisation import (LORENZ_X_LIN, LORENZ_X_LOG, classify_localisation, concentration_L, half_weight_fraction,
                               lorenz_curve, lorenz_index, lorenz_measures, mean_field_weights, real_graph_lorenz,
                               scan_lorenz, summarise_lorenz)


def test_concentration_L_reference_values():
    N = 10_000
    assert concentration_L(np.ones(N)) == pytest.approx(0.0, abs=1e-12)
    single = np.zeros(N)
    single[17] = 1.0
    assert concentration_L(single) == pytest.approx(np.log10(N / np.e), abs=0.01)
    even = np.zeros(N)
    even[:100] = 1.0                                          # spread evenly over m = 100 nodes
    assert concentration_L(even) == pytest.approx(np.log10(N / 100), abs=0.02)
    rng = np.random.default_rng(0)
    p = rng.exponential(size=N)
    assert concentration_L(p) == pytest.approx(concentration_L(rng.permutation(p)))   # order of the nodes is irrelevant


def test_concentration_L_matches_integral_definition():
    """L equals the mean over weight levels y of log10(y / x(y)), up to the exact constant c_N - log10(e)."""
    rng = np.random.default_rng(1)
    N = 2000
    p = rng.pareto(1.5, N) + 0.01
    p /= p.sum()
    C = np.cumsum(np.sort(p)[::-1])
    y = (np.arange(400_000) + 0.5) / 400_000
    x = (np.minimum(np.searchsorted(C, y), N - 1) + 1) / N
    integral = np.mean(np.log10(y / x))
    c_N = np.mean(np.log10(N / np.arange(1, N + 1)))
    assert integral == pytest.approx(concentration_L(p) + c_N - np.log10(np.e), abs=2e-4)


def test_lorenz_curve_and_index():
    rng = np.random.default_rng(2)
    p = rng.exponential(size=500)
    x, y = lorenz_curve(p, p)                                 # relative to itself: the bisector
    np.testing.assert_allclose(x, y)
    assert lorenz_index(x, y) == pytest.approx(0.0, abs=1e-12)
    x, y = lorenz_curve(p)                                    # uniform reference: x = fraction of nodes
    np.testing.assert_allclose(x, np.arange(501) / 500)
    assert np.all(np.diff(y) >= 0) and y[-1] == pytest.approx(1.0) and 0 < lorenz_index(x, y) < 1
    assert half_weight_fraction(np.ones(10)) == pytest.approx(0.5)
    assert half_weight_fraction([0.6, 0.2, 0.2]) == pytest.approx(1 / 3)


def test_mean_field_weights():
    deg = np.array([1, 2, 4, 8])
    np.testing.assert_allclose(mean_field_weights(deg, 1.0), 0.25)
    np.testing.assert_allclose(mean_field_weights(deg, 0.0), deg ** 2 / np.sum(deg ** 2))


def test_lorenz_measures_hub_regime_and_kappa_one():
    A = erased_configuration_adjacency(20_000, 3.6, d_min=3, d_max=int(np.sqrt(20_000)), seed=4)
    df, cur = lorenz_measures(A, [0.0, 1.0], curves=True)
    df["cls"] = classify_localisation(df)
    hub, flat = df.iloc[0], df.iloc[1]
    assert hub["cls"] == "hub" and hub["dL"] > 1 and hub["w_star"] > 0.8 and hub["f_star"] < 0.05
    assert flat["cls"] == "none"
    for col in ("L", "L_ref", "dL", "dw_hub", "dw_star", "dw_union", "dw_core"):
        assert flat[col] == pytest.approx(0.0, abs=1e-9)         # kappa = 1: eigenvector = mean field = uniform
    assert hub["m_union"] >= 1 and hub["f_union"] <= 0.10
    assert cur["y_lin"].shape == (2, len(LORENZ_X_LIN))
    np.testing.assert_allclose(cur["y_lin"][:, -1], 1.0, atol=1e-6)
    np.testing.assert_allclose(cur["y_lin"][1], LORENZ_X_LIN, atol=1e-6)         # uniform: the bisector
    np.testing.assert_allclose(cur["y_rel"][1], LORENZ_X_LIN, atol=1e-6)


def test_classify_localisation_rules():
    base = dict(dL=0.5, f_star=0.01, dw_star=0.0, f_union=0.05, dw_union=0.0, f_core=0.02, dw_core=0.0)
    rows = [dict(base, dw_star=0.3),                              # hub
            dict(base, dw_star=0.05, dw_union=0.2),               # multi-hub
            dict(base, dw_core=0.2),                              # core
            dict(base, dw_star=0.3, dw_core=0.4),                 # core beats the star
            dict(base, dL=-0.3),                                  # below mean field
            dict(base, dL=0.05, dw_star=0.3),                     # within the reference: no class
            dict(base, dw_star=0.3, f_star=0.2),                  # star too big
            dict(base, dw_star=np.nan, f_star=np.nan, dw_union=0.2)]   # no qualifying star -> multi-hub
    got = list(classify_localisation(pd.DataFrame(rows)))
    assert got == ["hub", "multi-hub", "core", "core", "below mean field", "none", "none", "multi-hub"]


def test_scan_lorenz_and_summary():
    df, cur = scan_lorenz([2.5, 3.5], [0.0, 1.0], sizes=[500, 1000], reps={500: 2, 1000: 1}, n_jobs=1, progress=False)
    assert len(df) == 2 * 2 * (2 + 1) * 2                        # cutoffs x gammas x graphs x kappas
    assert all(v.shape[0] == len(df) for v in cur.values())
    i = df.index[(df["kappa"] == 1.0)]
    np.testing.assert_allclose(cur["y_lin"][i], np.tile(LORENZ_X_LIN, (len(i), 1)), atol=1e-6)
    assert (df.loc[i, "cls"] == "none").all()
    s = summarise_lorenz(df)
    assert len(s) == 2 * 2 * 2 * 2 and set(s["cls"]) <= set(["hub", "multi-hub", "core", "below mean field", "none"])
    np.testing.assert_allclose(s.filter(like="share_").sum(axis=1), 1.0)
    b = scan_lorenz([2.5], [0.0, 0.5], sizes=[500], reps=2, cutoffs=("sqrt",), n_jobs=2, progress=False)[0]
    a = scan_lorenz([2.5], [0.0, 0.5], sizes=[500], reps=2, cutoffs=("sqrt",), n_jobs=1, progress=False)[0]
    np.testing.assert_allclose(a["L"].to_numpy(), b["L"].to_numpy())


def test_rewire_return_index_and_real_graph_lorenz():
    A = erased_configuration_adjacency(400, 2.5, d_min=3, seed=7)
    B, idx = rewire_degree_preserving(A, swaps_per_edge=2, seed=0, return_index=True)
    np.testing.assert_array_equal(_deg(B), _deg(A)[idx])
    out = real_graph_lorenz(A, [0.0, 1.0], reps=3, swaps_per_edge=2, n_jobs=1)
    m = out["measures"]
    assert set(m["reference"]) == {"mean field", "rewired"} and len(m) == 4
    assert len(out["rewired_L"]) == 3 * 2
    flat = m[m["kappa"] == 1.0]
    np.testing.assert_allclose(flat["dL"], 0.0, atol=1e-9)
    assert out["curves"]["rewired"]["y_rel"].shape == (2, len(LORENZ_X_LIN))


def test_real_graph_lorenz_rewired_spread():
    A = erased_configuration_adjacency(400, 2.5, d_min=3, seed=8)
    out = real_graph_lorenz(A, [0.0, 0.5, 1.0], reps=3, swaps_per_edge=2, n_hubs=5, n_jobs=1)
    rc, rs = out["rewired_curves"], out["rewired_sets"]
    assert rc.shape == (3, 3, len(LORENZ_X_LOG))
    np.testing.assert_allclose(rc[:, :, -1], 1.0, atol=1e-5)                    # every curve ends at 1
    assert rs["stars"].shape == (3, 3, 5) and rs["core"].shape == (3, 3) and rs["union"].shape == (3, 3)
    m = out["measures"]
    ref = m[m["reference"] == "rewired"].reset_index(drop=True)
    w_ref_core = ref["w_core"] - ref["dw_core"]                                   # the mean rewired weight on the core
    np.testing.assert_allclose(rs["core"].mean(axis=0), w_ref_core, atol=1e-9)
    np.testing.assert_allclose(rs["stars"][:, :, 0].mean(axis=0), ref["w_hub"] - ref["dw_hub"], atol=1e-9)
    for r in range(3):                                                            # L of each curve's vector matches
        np.testing.assert_allclose(out["rewired_L"].query("rep == @r")["L"].to_numpy()[2], 0.0, atol=1e-9)


# ---------------------------------------------------------------------------------- analytic hub / bulk prediction

def test_power_sum_matches_direct_sum():
    for s in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.7, 2.5, 3.9):
        for a, b in ((3, 50), (3, 5000), (7, 123_456)):
            k = np.arange(a, b + 1, dtype=float)
            assert loc._power_sum(s, a, b)[0] == pytest.approx((k ** -s).sum(), rel=1e-10)
    assert loc._power_sum(2.0, 5, 4)[0] == 0.0


@pytest.mark.parametrize("cutoff", ["sqrt", "none"])
def test_typical_max_degree_matches_direct_count(cutoff):
    for gamma in (2.2, 3.0, 4.0):
        for n in (1_000, 10_000, 1_000_000):
            cap = int(np.sqrt(n)) if cutoff == "sqrt" else n - 1
            k = np.arange(3, cap + 1)
            p = k ** -gamma / (k ** -gamma).sum()
            tail = np.cumsum(p[::-1])[::-1]                          # P(K >= k)
            assert loc.typical_max_degree(gamma, n, 3, cutoff) == k[n * tail >= 1].max()
    assert 1e79 < loc.typical_max_degree(2.0, 1e80, 3, "none") < 1e80   # no overflow far beyond any graph


def test_hub_bulk_prediction_matches_explicit_moments_and_limits():
    d = loc.hub_bulk_prediction([2.4, 3.5], [0.0, 0.5, 1.0], [10_000], cutoff="sqrt")
    for _, r in d.iterrows():                                         # the formulas, from explicit sums
        k = np.arange(3, int(r.d_max) + 1, dtype=float)
        p = k ** -r.gamma
        m = lambda e: (p * k ** e).sum() / (p * k).sum()
        assert r.star == pytest.approx(np.sqrt(r.d_max ** (1 - r.kappa) * m(1 - r.kappa)), rel=1e-9)
        assert r.bulk == pytest.approx(m(2 - r.kappa), rel=1e-9)
    assert np.allclose(d.loc[d.kappa == 1.0, "bulk"], 1.0)              # kappa = 1: rho = 1, the bulk wins
    assert (d.loc[d.kappa == 1.0, "log_ratio"] < 0).all()
    # far beyond any graph the hub side is gamma > (5 - kappa) / 2, up to kappa close to 1
    kap = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    for cutoff in ("sqrt", "none"):
        big = loc.hub_bulk_prediction([2.2, 2.4, 3.0], kap, [1e80], cutoff=cutoff)
        for g, edge in ((2.2, 0.6), (2.4, 0.2), (3.0, 0.0)):
            hub = big.loc[np.isclose(big.gamma, g) & (big.log_ratio > 0), "kappa"]
            assert abs(hub.min() - edge) <= 0.05 and hub.max() >= 0.95
        small = loc.hub_bulk_prediction([2.4], kap, [1e6], cutoff=cutoff)
        assert (small.log_ratio < 0).all()                            # at 1e6 the bulk still wins at gamma = 2.4
    with pytest.raises(ValueError):
        loc.typical_max_degree(3.0, 1000, cutoff="other")


def test_two_mode_solves_its_cubic_and_matches_explicit_moments():
    d = loc.hub_bulk_two_mode([2.4, 3.5], [0.0, 0.3, 0.7, 1.0], [10_000, 1e80], cutoff="sqrt")
    for _, r in d[d.n == 10_000].iterrows():                          # the formulas, from explicit sums
        k = np.arange(3, int(r.d_max) + 1, dtype=float)
        p = k ** -r.gamma
        m = lambda e: (p * k ** e).sum() / (p * k).sum()
        star2 = np.sqrt(r.d_max ** (1 - r.kappa) * m(1 - r.kappa) + m(2 - 2 * r.kappa) - m(1 - 2 * r.kappa))
        assert r.star2 == pytest.approx(star2, rel=1e-9) and r.bulk == pytest.approx(m(2 - r.kappa), rel=1e-9)
        beta = r.d_max ** (2 - r.kappa) / (10_000 * (p * k).sum() / p.sum())
        rest = r.bulk - beta
        assert (r.top ** 2 - star2 ** 2) * (r.top - rest) == pytest.approx(r.bulk * beta * rest, rel=1e-7, abs=1e-9)
    assert (d.top >= np.maximum(d.star2, d.bulk) * (1 - 1e-9)).all()   # the two modes repel
    assert (d.star2 >= d.star).all() and d.dw.between(0, 1).all() and d.share.between(0, 1).all()
    same = loc.hub_bulk_prediction([2.4, 3.5], [0.0, 0.3, 0.7, 1.0], [10_000, 1e80], cutoff="sqrt")
    assert np.allclose(d.star, same.star) and np.allclose(d.bulk, same.bulk)
    assert (d.loc[d.kappa == 1.0, "dw"] < 0.02).all()                   # kappa = 1: no hub


def test_two_mode_transition_is_wide_at_small_sizes():
    kap = np.round(np.arange(0.0, 0.991, 0.01), 2)
    gap = {}
    for n in (1e3, 1e6):
        d = loc.hub_bulk_two_mode([4.0], kap, [n], cutoff="sqrt")
        crossing = d.loc[d.star2 > d.bulk, "kappa"].max()             # eigenvalue crossing
        edge = d.loc[d.dw >= 0.1, "kappa"].max()                      # where the hub's star still holds 0.1 beyond mean field
        assert edge >= crossing
        gap[n] = edge - crossing
    assert gap[1e3] > 0.2 and gap[1e6] < 0.05


def test_two_mode_from_degrees_against_a_graph():
    from scipy.sparse.linalg import eigsh
    A = loc.erased_configuration_adjacency(10_000, 3.6, d_min=3, seed=0)        # no cutoff: one dominant hub
    deg = np.asarray(A.sum(axis=1)).ravel()
    hub = deg.argmax()
    star = np.r_[hub, A[[hub]].indices]
    pred = loc.two_mode_from_degrees(deg, [0.0, 0.3])
    for _, r in pred.iterrows():
        S = sp.diags(deg ** (-r.kappa / 2)) @ A @ sp.diags(deg ** (-r.kappa / 2))
        lam, u = eigsh(S, k=1, which="LA")
        p = deg ** -r.kappa * u[:, 0] ** 2
        assert r.top == pytest.approx(lam[0], rel=0.03)
        assert abs(r.top - lam[0]) < abs(max(r.star, r.bulk) - lam[0])   # better than the larger of the two estimates
        assert abs(r.share + (1 - r.share) * r.w_mf - p[star].sum() / p.sum()) < 0.12
    with pytest.raises(ValueError):
        loc.two_mode_from_degrees([3, 0, 2], [0.5])



def test_link_probabilities_reproduce_the_degrees_and_stay_below_one():
    deg = np.r_[np.full(300, 3), np.full(40, 12), 150, 250]                    # two hubs above sqrt(sum(deg)) = 43
    d, n, P = loc.link_probabilities(deg)
    np.testing.assert_array_equal(d, [3, 12, 150, 250])
    np.testing.assert_array_equal(n, [300, 40, 1, 1])
    np.testing.assert_allclose(P @ n - np.diag(P), d, rtol=1e-9)              # expected degree, self-pairs excluded
    assert P.max() < 1 and 150 * 250 / deg.sum() > 1                           # where the rank-one mean field exceeds 1
    flat = np.r_[np.full(900, 3), np.full(100, 6)]                             # no hub: the rank-one mean field
    d, n, P = loc.link_probabilities(flat)
    np.testing.assert_allclose(P, np.outer(d, d) / flat.sum(), rtol=0.02)
    for bad in ([3, 0, 2], [5, 1, 1], [2]):
        with pytest.raises(ValueError):
            loc.link_probabilities(bad)


def test_hub_star_from_degrees_is_exact_for_regular_graphs_and_at_kappa_one():
    r = loc.hub_star_from_degrees([4] * 50, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(r.top, [4.0, 2.0, 1.0], rtol=1e-8)             # d^(1 - kappa)
    np.testing.assert_allclose(r.dw, 0.0, atol=1e-9)
    np.testing.assert_allclose(r.w_star, 5 / 50, rtol=1e-8)                   # the hub and its four neighbours
    A = erased_configuration_adjacency(5000, 2.5, d_min=3, seed=2)             # heavy tail, no cutoff
    r = loc.hub_star_from_degrees(_deg(A), [1.0]).iloc[0]
    assert r.top == pytest.approx(1.0, abs=1e-6) and abs(r.dw) < 1e-6          # D^-1 A is row-stochastic


def _planted_hub_graph(n, gamma, hub_degree, seed):
    from gnar.utils.graphs import powerlaw_degree_sequence
    rng = np.random.default_rng(seed)
    deg = powerlaw_degree_sequence(n, gamma, d_min=3, d_max=int(np.sqrt(n)), rng=rng)
    deg[0] = hub_degree
    deg[0] += deg.sum() % 2
    stubs = np.repeat(np.arange(n), deg)
    rng.shuffle(stubs)
    return largest_component(adjacency_from_edges(stubs[0::2], stubs[1::2], n))[0]


@pytest.mark.parametrize("gamma, times_cutoff", [(3.5, 2.0), (3.5, 8.0), (2.6, 2.0), (2.6, 16.0)])
def test_hub_star_from_degrees_against_graphs_with_a_planted_hub(gamma, times_cutoff):
    # one hub clearly above the others; a hub of the size of its competitors is outside what the prediction covers
    n, kappas = 20_000, [0.0, 0.4, 0.8]
    base = _deg(_planted_hub_graph(n, gamma, 3, seed=5))
    A = _planted_hub_graph(n, gamma, int(times_cutoff * np.sqrt(base.sum())), seed=5)
    deg = _deg(A)
    assert deg.max() / np.sqrt(deg.sum()) > 0.8 * min(times_cutoff, 6)         # the hub is where it was planted
    pred = loc.hub_star_from_degrees(deg, kappas)
    meas = loc.lorenz_measures(A, kappas)
    two = loc.two_mode_from_degrees(deg, kappas)
    for i, kap in enumerate(kappas):
        top = extreme_eigenpairs(A, kap, ends=("top",))["top"][0]
        assert pred.top[i] == pytest.approx(top, rel=0.04)
        assert abs(pred.dw[i] - meas.dw_hub[i]) < 0.08
    if times_cutoff >= 8:                                                      # where the rank-one mean field fails
        top0 = extreme_eigenpairs(A, 0.0, ends=("top",))["top"][0]
        assert abs(pred.top[0] - top0) < 0.3 * abs(two.top[0] - top0)
        assert np.abs(pred.dw - meas.dw_hub).mean() < 0.3 * np.abs(two.dw - meas.dw_hub).mean()


def test_scan_hub_star_predicts_the_graphs_of_scan_lorenz():
    args = dict(gammas=[2.6, 3.6], kappas=[0.0, 0.5], sizes=[2000], reps=2, d_min=3, cutoffs=("sqrt", "none"), seed=3)
    sim, _ = loc.scan_lorenz(**args, n_jobs=1, progress=False)
    pred = loc.scan_hub_star(**args, n_jobs=1, progress=False)
    keys = ["cutoff", "n", "gamma", "rep", "kappa"]
    assert len(pred) == len(sim) == 16
    pd.testing.assert_frame_equal(pred[keys], sim[keys])                       # same rows, same order
    np.testing.assert_array_equal(pred.N, sim.N)                               # same graphs (same largest component)
    A = loc._lorenz_scan_graph(2000, 3.6, 1, 3, "none", 3)
    one = pred[(pred.cutoff == "none") & (pred.gamma == 3.6) & (pred.rep == 1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(one.drop(columns=["cutoff", "n", "gamma", "rep", "N"]),
                                  loc.hub_star_from_degrees(_deg(A), [0.0, 0.5]))
    with pytest.raises(ValueError):
        loc.scan_hub_star([3.0], [0.0], [100], 1, cutoffs=("log",))


def test_hub_star_from_degrees_gives_the_configuration_model_eigenvalue_without_hubs():
    # Dionigi, Garlaschelli, Hazra, den Hollander (2023): E[lambda_1] = m2/m1 + m1 m3 / m2^2 - 1 for fixed degrees
    # (m_k = sum d^k), one less than with independent links; the fixed-degree term of the prediction must supply the -1
    d = np.random.default_rng(0).integers(20, 61, 20_000).astype(float)
    m1, m2, m3 = d.sum(), (d ** 2).sum(), (d ** 3).sum()
    top = loc.hub_star_from_degrees(d, [0.0]).top[0]
    assert top == pytest.approx(m2 / m1 + m1 * m3 / m2 ** 2 - 1, abs=0.02)


def test_hub_star_from_degrees_tends_to_the_planted_hub_limit():
    # Martin, Zhang & Newman (2014): random graph of mean degree c plus one hub of degree d > c (c + 1), N -> infinity:
    # top eigenvalue d / sqrt(d - c), weight of the hub (d - 2c) / (2d - 2c)
    deg = np.maximum(np.random.default_rng(1).poisson(10, 100_000), 1).astype(float)
    c = deg.mean()
    for d in (300.0, 1000.0):
        deg[0] = d
        r = loc.hub_star_from_degrees(deg, [0.0]).iloc[0]
        assert r.top == pytest.approx(d / np.sqrt(d - c), rel=0.01)
        assert r.w_hub == pytest.approx((d - 2 * c) / (2 * d - 2 * c), abs=0.01)
    deg[0] = 60.0                                                              # below the threshold: the collective mode
    r = loc.hub_star_from_degrees(deg, [0.0]).iloc[0]
    assert r.w_hub < 0.01 and r.top == pytest.approx((deg ** 2).sum() / deg.sum(), rel=0.02)


def test_sender_weights_are_the_left_eigenvector():
    A = erased_configuration_adjacency(300, 2.8, d_min=2, seed=4)
    deg = _deg(A)
    for kap in (0.0, 0.4, 1.0):
        W = (deg ** -kap)[:, None] * A.toarray()
        ev, left = np.linalg.eig(W.T)                                          # left eigenvectors of D^-kappa A
        w = np.abs(left[:, ev.real.argmax()].real)
        p = extreme_eigenpairs(A, kap, ends=("top",))["top"][1]
        np.testing.assert_allclose(loc.sender_weights(deg, p, kap), w ** 2 / (w ** 2).sum(), atol=1e-9)
    np.testing.assert_allclose(loc.sender_weights(deg, np.full(len(deg), 1.0), 1.0), deg ** 2 / (deg ** 2).sum())
    np.testing.assert_allclose(loc.mean_field_weights(deg, 0.3, "senders"), deg ** 2 / (deg ** 2).sum())
    with pytest.raises(ValueError):
        loc.mean_field_weights(deg, 0.3, "left")


def test_lorenz_measures_for_senders():
    H, kappas = 200, [0.0, 0.5, 1.0]
    star = _adj(nx.star_graph(H))                                              # node 0 is the hub
    s = lorenz_measures(star, kappas, side="senders")
    np.testing.assert_allclose(s.w_node, [H ** k / (1 + H ** k) for k in kappas], rtol=1e-9)   # hub: mainly a sender
    r = lorenz_measures(star, kappas)
    np.testing.assert_allclose(r.w_node, [1 / (1 + H ** k) for k in kappas], rtol=1e-9)        # and less of a receiver
    A = erased_configuration_adjacency(3000, 3.5, d_min=3, seed=1)
    deg = _deg(A)
    r, s = lorenz_measures(A, kappas), lorenz_measures(A, kappas, side="senders")
    cols = ["L", "dL", "w_hub", "dw_hub", "w_node"]
    np.testing.assert_allclose(s.loc[0, cols].astype(float), r.loc[0, cols].astype(float), atol=1e-12)   # kappa = 0
    assert s.L_ref.nunique() == 1                                              # mean-field senders: d^2 at every kappa
    assert abs(s.dL[2]) < 1e-9 and abs(s.dw_hub[2]) < 1e-9                     # kappa = 1: exactly d^2
    assert s.w_node[2] == pytest.approx(deg.max() ** 2 / (deg ** 2).sum())
    assert s.L[1] > r.L[1] and s.w_node[1] > r.w_node[1]                       # senders lean to high degree
    with pytest.raises(ValueError):
        lorenz_measures(A, kappas, side="both")


def test_scans_and_real_graph_measures_for_senders():
    args = dict(gammas=[3.5], kappas=[0.0, 0.5], sizes=[1500], reps=1, cutoffs=("sqrt",), seed=2, n_jobs=1, progress=False)
    rec, snd = scan_lorenz(**args)[0], scan_lorenz(**args, side="senders")[0]
    A = loc._lorenz_scan_graph(1500, 3.5, 0, 3, "sqrt", 2)
    direct = lorenz_measures(A, [0.0, 0.5], side="senders")
    np.testing.assert_allclose(snd[["L", "dL", "dw_hub", "w_node"]], direct[["L", "dL", "dw_hub", "w_node"]], atol=1e-10)
    assert snd.L[1] > rec.L[1]
    out = real_graph_lorenz(A, [0.0, 0.5], reps=2, swaps_per_edge=2, n_jobs=1, side="senders")
    mf = out["measures"][out["measures"].reference == "mean field"].reset_index(drop=True)
    np.testing.assert_allclose(mf[["L", "dL", "dw_hub"]], direct[["L", "dL", "dw_hub"]], atol=1e-10)
    rw = out["measures"][out["measures"].reference == "rewired"]
    assert np.isfinite(rw[["L", "dL"]].to_numpy()).all()


@pytest.mark.parametrize("gamma, times_cutoff", [(3.5, 2.0), (3.5, 8.0), (2.6, 2.0), (2.6, 16.0)])
def test_hub_star_from_degrees_senders_against_graphs_with_a_planted_hub(gamma, times_cutoff):
    n, kappas = 20_000, [0.0, 0.4, 0.8]
    base = _deg(_planted_hub_graph(n, gamma, 3, seed=5))
    A = _planted_hub_graph(n, gamma, int(times_cutoff * np.sqrt(base.sum())), seed=5)
    pred = loc.hub_star_from_degrees(_deg(A), kappas)
    meas = loc.lorenz_measures(A, kappas, side="senders")
    assert pred.dw_send[0] == pytest.approx(pred.dw[0], abs=1e-12)             # kappa = 0: senders are receivers
    np.testing.assert_allclose(pred.dw_send, meas.dw_hub, atol=0.08)
    np.testing.assert_allclose(pred.w_hub_send, meas.w_node, atol=0.08)
    r = loc.hub_star_from_degrees([4] * 50, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(r.dw_send, 0.0, atol=1e-9)
