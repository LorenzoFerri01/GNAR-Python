import importlib.util
import os

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from gnar import KappaGNAR, NodewiseModel
from gnar.benchmark import (ModelForecasts, _quantile_mean, ar_forecasts, arma11_forecasts, chronos_forecasts,
                            clark_west, comparison_table, degree_groups, diebold_mariano, group_comparison, n_train_for,
                            nested_forecasts, newey_west_t, oos_r2, split_half_reliability)
from gnar.utils.graphs import powerlaw_configuration_graph


@pytest.fixture(scope="module")
def data():
    A = nx.to_scipy_sparse_array(powerlaw_configuration_graph(120, gamma=2.5, k_min=2, seed=1), format="csr")
    np.random.seed(2)
    Y = KappaGNAR(A, alpha=0.3, b=0.5, kappa=0.5, mean=2.0).simulate(400)
    return A, Y


def test_n_train_for():
    assert n_train_for(100) == 80 and n_train_for(731) == 585
    with pytest.raises(ValueError):
        n_train_for(100, 1.5)


def test_oos_r2():
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((50, 4)) + 3
    mu = Y[:40].mean(axis=0)
    assert oos_r2(Y, np.tile(mu, (10, 1)), 40) == pytest.approx(0.0)       # training mean scores exactly 0
    assert oos_r2(Y, Y[40:], 40) == pytest.approx(1.0)


def test_nested_forecasts(data):
    A, Y = data
    n_train = n_train_for(len(Y))
    fc, seq, table = nested_forecasts(A, Y, n_train, n_boot=9, seed=0)
    assert set(fc) == {"AR", "G", "K", "S", "L"} and seq.selected in fc
    mu = Y[:n_train].mean(axis=0)
    K = KappaGNAR(A, ts=Y[:n_train])
    expected = mu + (K.phi() @ (Y[n_train - 1:-1] - mu).T).T
    np.testing.assert_allclose(fc["K"].forecasts, expected)
    r2 = {k: oos_r2(Y, f.forecasts, n_train) for k, f in fc.items()}
    assert r2["K"] > 0.1 and r2["K"] > r2["AR"]                             # data come from K
    assert fc["AR"].n_coef == 1 and fc["L"].n_coef == 2 * A.shape[0]
    assert all(np.isfinite(f.insample_adjusted) for f in fc.values())


def test_ar_forecasts_match_least_squares():
    rng = np.random.default_rng(3)
    Y = rng.standard_normal((60, 3)).cumsum(axis=0) * 0.1 + rng.standard_normal((60, 3))
    n_train, p = 45, 2
    f = ar_forecasts(Y, n_train, p)
    mu = Y[:n_train].mean(axis=0)
    for j in range(3):
        x = Y[:, j] - mu[j]
        design = np.column_stack([x[p - k:n_train - k] for k in range(1, p + 1)])
        coef = np.linalg.lstsq(design, x[p:n_train], rcond=None)[0]
        pred = mu[j] + np.column_stack([x[n_train - k:len(x) - k] for k in range(1, p + 1)]) @ coef
        np.testing.assert_allclose(f.forecasts[:, j], pred)
    assert f.n_coef == 3 * p


def test_arma_beats_ar1_on_noisy_ar():
    # AR(1) observed with measurement noise: ARMA(1,1) is the right model and should forecast at least as well
    rng = np.random.default_rng(4)
    T, N = 400, 8
    s = np.zeros((T, N))
    for t in range(1, T):
        s[t] = 0.9 * s[t - 1] + rng.standard_normal(N) * 0.5
    Y = s + rng.standard_normal((T, N)) * 1.5
    n_train = 320
    r_arma = oos_r2(Y, arma11_forecasts(Y, n_train).forecasts, n_train)
    r_ar1 = oos_r2(Y, ar_forecasts(Y, n_train, 1).forecasts, n_train)
    assert r_arma > r_ar1


def test_split_half_reliability():
    rng = np.random.default_rng(5)
    T, N = 20000, 5
    signal = rng.standard_normal((T, N))
    noise_sd = np.array([0.5, 1.0, 1.0, 2.0, 3.0])
    a = signal + rng.standard_normal((T, N)) * noise_sd * np.sqrt(2)          # half-measurements: twice the noise var
    b = signal + rng.standard_normal((T, N)) * noise_sd * np.sqrt(2)
    full = signal + (a - signal + b - signal) / 2
    rel = split_half_reliability(a, b, full)
    true = 1 / (1 + noise_sd ** 2)
    np.testing.assert_allclose(rel.full.to_numpy(), true, atol=0.04)
    assert 0 < rel.pooled < 1
    mask = np.ones((T, N), dtype=bool); mask[:10] = False
    assert split_half_reliability(a, b, full, mask).full.shape == (N,)


def test_quantile_mean():
    from scipy.stats import expon
    levels = [0.01, 0.05] + [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)] + [0.95, 0.99]
    assert _quantile_mean(levels, expon.ppf(levels)[None])[0] == pytest.approx(1.0, abs=0.01)


def test_comparison_table(data):
    A, Y = data
    n_train = n_train_for(len(Y))
    f = ar_forecasts(Y, n_train, 1)
    rel = split_half_reliability(Y + 0.1, Y - 0.1, Y)
    tab = comparison_table(Y, n_train, [f, ModelForecasts("X", f.forecasts, np.nan, np.nan)], selected="X",
                           reliability=rel)
    assert list(tab.index) == ["per-node AR(1)", "X (selected)", "ceiling: signal share (split-half)"]
    assert tab.loc["X (selected)", "out-of-sample"] == tab.loc["per-node AR(1)", "out-of-sample"]


@pytest.mark.skipif(importlib.util.find_spec("chronos") is None or not os.environ.get("GNAR_TEST_CHRONOS"),
                    reason="needs chronos-forecasting and GNAR_TEST_CHRONOS=1 (downloads the model)")
def test_chronos_smoke(data):
    _, Y = data
    Y = Y[:60, :5]
    for joint in (False, True):
        f = chronos_forecasts(Y, 55, joint=joint, device="cpu")
        assert f.forecasts.shape == (5, 5) and np.all(np.isfinite(f.forecasts))


def test_newey_west_t():
    rng = np.random.default_rng(0)
    t, p = newey_west_t(np.zeros(50))
    assert (t, p) == (0.0, 1.0)
    # mean-zero white noise: |t| rarely large
    ts = [newey_west_t(rng.standard_normal(300))[0] for _ in range(200)]
    assert np.mean(np.abs(ts) > 1.96) < 0.12
    # positively autocorrelated series: the Newey-West standard error is larger than the naive one
    e = rng.standard_normal(2000)
    d = np.empty_like(e); d[0] = e[0]
    for i in range(1, len(e)):
        d[i] = 0.7 * d[i - 1] + e[i]
    d += 0.1
    naive = d.mean() / (d.std() / np.sqrt(len(d)))
    assert abs(newey_west_t(d)[0]) < abs(naive)


def test_diebold_mariano_and_clark_west():
    rng = np.random.default_rng(1)
    T, N = 400, 20
    x = rng.standard_normal((T, N))
    y = 0.5 * x + rng.standard_normal((T, N))
    small, big = np.zeros((T, N)), 0.5 * x
    t, p = diebold_mariano(((y - small) ** 2).sum(axis=1), ((y - big) ** 2).sum(axis=1))
    assert t > 5 and p < 1e-6                              # the large model is clearly better
    t_cw, p_cw = clark_west(y, small, big)
    assert t_cw > 5 and p_cw < 1e-6
    # null: the large model only adds estimation noise; DM penalises it, CW corrects for it
    noisy = small + 0.3 * rng.standard_normal((T, N))
    y0 = rng.standard_normal((T, N))
    t_dm0, _ = diebold_mariano(((y0 - small) ** 2).sum(axis=1), ((y0 - noisy) ** 2).sum(axis=1))
    t_cw0, _ = clark_west(y0, small, noisy)
    assert t_dm0 < -2 and abs(t_cw0) < 3


def test_degree_groups():
    star = nx.to_scipy_sparse_array(nx.star_graph(9), format="csr")          # node 0 is the centre
    g = degree_groups(star, n_bins=2)
    classes = [v for k, v in g.items() if k.startswith("degree class")]
    assert sorted(np.concatenate(classes).tolist()) == list(range(10))
    assert g["largest hub (degree 9)"].tolist() == [0]
    assert g["neighbours of the largest hub"].tolist() == list(range(1, 10))
    assert len(g["all nodes"]) == 10 and any(k.startswith("max K-core") for k in g)


def test_group_comparison(data):
    A, Y = data
    n_train = n_train_for(len(Y))
    fc, _, _ = nested_forecasts(A, Y, n_train)
    tab = group_comparison(Y, fc["G"].forecasts, fc["K"].forecasts, n_train, degree_groups(A, n_bins=4))
    allrow = tab.loc["all nodes"]
    assert allrow["R2 small"] == pytest.approx(oos_r2(Y, fc["G"].forecasts, n_train))
    assert allrow["R2 large"] == pytest.approx(oos_r2(Y, fc["K"].forecasts, n_train))
    assert allrow["gain (points)"] == pytest.approx(100 * (allrow["R2 large"] - allrow["R2 small"]))
    assert {"DM t", "CW t", "share of nodes improved"} <= set(tab.columns)
    assert tab["nodes"].iloc[:4].sum() == A.shape[0]
