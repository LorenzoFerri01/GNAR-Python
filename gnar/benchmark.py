"""
Out-of-sample comparison of forecasting models on network time series.

Every model is fitted once on the first n_train time steps (fixed parameters) and then makes one-step-ahead forecasts
of each later time step from the *actual* values up to the previous step. Forecasts are scored by the out-of-sample
share of variance explained,

    R2_out = 1 - sum_test (y - forecast)^2 / sum_test (y - training mean)^2,

pooled over nodes and test days: R2_out > 0 means beating the forecast "each node's training mean". All series are
demeaned with their training means before fitting, as in GNAR.

Models: the nested chain AR, G, K, S, L of gnar.comparison; per-node autoregressions AR(p) and ARMA(1,1) without network;
and, if the optional dependency chronos-forecasting is installed, the pretrained Chronos-2 model (zero-shot, univariate
or with all nodes as one multivariate input).

The module also estimates how much of the variance is signal rather than measurement noise, from two independent
noisy measurements of the same quantity (split-half reliability), and tests whether one set of forecasts is more accurate
than another (Diebold-Mariano; Clark-West for nested models), overall and by group of nodes (e.g. degree classes).
"""
from __future__ import annotations

import contextlib
import io
import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gnar.comparison import MODELS, ModelComparison


def n_train_for(T: int, test_share: float = 0.2) -> int:
    """Number of training time steps when the last test_share of the T steps is held out."""
    if not 0 < test_share < 1:
        raise ValueError("test_share must be in (0, 1).")
    n_train = int(round(T * (1 - test_share)))
    if not 5 <= n_train < T:
        raise ValueError("Too few time steps for this split.")
    return n_train


def oos_r2(Y: np.ndarray, forecasts: np.ndarray, n_train: int) -> float:
    """Pooled out-of-sample share of variance explained of one-step forecasts of Y[n_train:] (see the module docstring)."""
    Y = np.asarray(Y, dtype=float)
    mu = Y[:n_train].mean(axis=0)
    actual = Y[n_train:]
    return float(1 - np.sum((actual - forecasts) ** 2) / np.sum((actual - mu) ** 2))


def _adjusted(rss: float, tss: float, n_obs: int, n_coef: int, n_means: int) -> float:
    # In-sample share adjusted for the fitted coefficients and the node means (as in an adjusted R^2)
    return float(1 - (rss / (n_obs - n_coef - n_means)) / (tss / (n_obs - n_means)))


@dataclass
class ModelForecasts:
    """One-step forecasts of the test period by one model, with its in-sample (training) fit."""
    name: str
    forecasts: np.ndarray            # (T - n_train, N)
    n_coef: float                    # fitted coefficients (NaN for pretrained models)
    insample_adjusted: float         # adjusted in-sample share on the training period (NaN if not applicable)
    seconds: float = np.nan


def nested_forecasts(A, Y, n_train: int, alpha: float = 0.05, tests: str = "combined", n_boot: int | None = None,
                     seed=None) -> tuple[dict, object, pd.DataFrame]:
    """
    Fit the nested models AR, G, K, S, L on the training period, select one with the sequential procedure (on the
    training period only), and forecast the test period with the fitted parameters.

    Returns:
        (forecasts, sequential, table): a dict model name -> ModelForecasts, the SequentialTestResult, and the
        training-period model table of ModelComparison.
    """
    Y = np.asarray(Y, dtype=float)
    N = Y.shape[1]
    t0 = time.perf_counter()
    comparison = ModelComparison(A, Y[:n_train])
    table = comparison.table()
    sequential = comparison.sequential_test(alpha=alpha, tests=tests, n_boot=n_boot, seed=seed)
    mu = Y[:n_train].mean(axis=0, keepdims=True)
    X = Y - mu
    tss = float(np.sum(X[1:n_train] ** 2))
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # identification warnings for K were already shown, if any
        for name in MODELS:
            model = comparison[name]
            phi = model.phi()
            forecasts = mu + (phi @ X[n_train - 1:-1].T).T
            rss = table.loc[name, "sigma_2"] * comparison.n_obs
            out[name] = ModelForecasts(name, forecasts, int(table.loc[name, "n_coef"]),
                                       _adjusted(rss, tss, comparison.n_obs, int(table.loc[name, "n_coef"]), N))
    seconds = time.perf_counter() - t0
    for f in out.values():
        f.seconds = seconds / len(out)
    return out, sequential, table


def ar_forecasts(Y, n_train: int, p: int) -> ModelForecasts:
    """Per-node autoregression with p own lags and no network, fitted by least squares on the training period."""
    Y = np.asarray(Y, dtype=float)
    T, N = Y.shape
    t0 = time.perf_counter()
    mu = Y[:n_train].mean(axis=0)
    X = Y - mu
    lags = lambda Z, start, stop: np.stack([Z[start - k:stop - k] for k in range(1, p + 1)], axis=2)   # (t, N, p)
    design, target = lags(X, p, n_train), X[p:n_train]
    XtX = np.einsum("tnk,tnl->nkl", design, design)
    Xty = np.einsum("tnk,tn->nk", design, target)
    coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]                                                 # (N, p)
    rss = float(np.sum((target - np.einsum("tnk,nk->tn", design, coef)) ** 2))
    tss = float(np.sum(target ** 2))
    forecasts = mu + np.einsum("tnk,nk->tn", lags(X, n_train, T), coef)
    return ModelForecasts(f"per-node AR({p})", forecasts, N * p, _adjusted(rss, tss, target.size, N * p, N),
                          time.perf_counter() - t0)


def arma11_forecasts(Y, n_train: int) -> ModelForecasts:
    """
    Per-node ARMA(1,1) without network, fitted by Gaussian maximum likelihood on the (demeaned) training period with
    statsmodels; the test period is filtered with the same parameters. An AR(1) process observed with independent
    measurement noise is an ARMA(1,1), so this model separates persistence from measurement noise.
    """
    from statsmodels.tsa.arima.model import ARIMA

    Y = np.asarray(Y, dtype=float)
    T, N = Y.shape
    t0 = time.perf_counter()
    mu = Y[:n_train].mean(axis=0)
    X = Y - mu
    forecasts = np.empty((T - n_train, N))
    rss = tss = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # convergence warnings on near-white-noise series
        for j in range(N):
            res = ARIMA(X[:n_train, j], order=(1, 0, 1), trend="n").fit()
            full = res.apply(X[:, j])
            forecasts[:, j] = full.predict(start=n_train, end=T - 1)
            fitted = res.predict(start=1, end=n_train - 1)
            rss += float(np.sum((X[1:n_train, j] - fitted) ** 2))
            tss += float(np.sum(X[1:n_train, j] ** 2))
    n_obs = (n_train - 1) * N
    return ModelForecasts("per-node ARMA(1,1)", forecasts + mu, 2 * N, _adjusted(rss, tss, n_obs, 2 * N, N),
                          time.perf_counter() - t0)


def _quantile_mean(levels, q: np.ndarray) -> np.ndarray:
    """Mean of a distribution from its quantiles at the given levels (last axis of q): the integral of the quantile
    function, by the midpoint rule over the cells between consecutive levels, with the outer quantiles covering the
    tails."""
    levels = np.asarray(levels, dtype=float)
    edges = np.r_[0.0, (levels[1:] + levels[:-1]) / 2, 1.0]
    return q @ np.diff(edges)


def chronos_forecasts(Y, n_train: int, joint: bool = False, point: str = "mean", model: str = "amazon/chronos-2",
                      device: str | None = None, batch_size: int = 256, progress: bool = False) -> ModelForecasts:
    """
    One-step forecasts with the pretrained Chronos-2 model (zero-shot: nothing is fitted). For each test day t, the
    context is the actual series up to t - 1. The point forecast is the mean of the predictive distribution, computed
    from its 21 predicted quantiles (Chronos-2's own "mean" output is the median), or the median if point="median".

    Parameters:
        joint (bool): False: each node is forecast on its own (univariate). True: all nodes form one multivariate
            input, so the model can use the information in the other series (memory grows quickly with N: about 8 GB
            for 1,000 nodes and 730 days).
        device: "mps", "cuda" or "cpu". Defaults to "mps" if available, otherwise "cuda" if available, otherwise "cpu".

    Requires the optional dependency: pip install "gnar[benchmarks]" (chronos-forecasting, PyTorch).
    """
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    quiet = io.StringIO()                         # loading messages and progress bars of torch / transformers
    try:
        with contextlib.redirect_stderr(quiet), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torch
            from chronos import Chronos2Pipeline
    except ImportError as err:
        raise ImportError('Chronos-2 needs the optional dependencies: pip install "gnar[benchmarks]".') from err

    Y = np.asarray(Y, dtype=float)
    T, N = Y.shape
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    if point not in ("mean", "median"):
        raise ValueError('point must be "mean" or "median".')
    with contextlib.redirect_stderr(quiet), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = Chronos2Pipeline.from_pretrained(model, device_map=device)
    levels = list(pipe.quantiles)
    X = Y.astype(np.float32)
    forecasts = np.empty((T - n_train, N))
    for i, t in enumerate(range(n_train, T)):
        context = X[:t].T[:, None, :] if not joint else X[:t].T[None, :, :]       # (N, 1, t) or (1, N, t)
        preds = pipe.predict(context, prediction_length=1, batch_size=max(batch_size, N if joint else 0))
        q = np.concatenate([p_.float().cpu().numpy().reshape(-1, len(levels)) for p_ in preds])        # (N, n_levels)
        forecasts[i] = _quantile_mean(levels, q) if point == "mean" else q[:, levels.index(0.5)]
        if device == "mps":                       # release cached GPU memory: contexts grow every day, and the cache
            torch.mps.empty_cache()               # would otherwise keep growing (17 GB instead of 8 GB for 1,000 nodes)
        elif device == "cuda":
            torch.cuda.empty_cache()
        if progress and (i + 1) % 20 == 0:
            print(f"  Chronos-2 ({'joint' if joint else 'univariate'}): {i + 1}/{T - n_train} days, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    return ModelForecasts(f"Chronos-2 ({'joint' if joint else 'univariate'})", forecasts, np.nan, np.nan,
                          time.perf_counter() - t0)


@dataclass
class Reliability:
    """
    Split-half reliability: how much of the variance of a measured series is signal rather than measurement noise.

    Attributes:
        half (pd.Series): per-node correlation between the two half-measurements.
        full (pd.Series): per-node reliability of the full measurement (Spearman-Brown: 2 r / (1 + r)), i.e. the share
            of its variance that is signal.
        pooled (float): signal share of the pooled variance, sum_i var_i full_i / sum_i var_i, comparable with the
            pooled shares of variance explained.
    """
    half: pd.Series
    full: pd.Series
    pooled: float = field(default=np.nan)


def split_half_reliability(Y_a, Y_b, Y_full, mask=None) -> Reliability:
    """
    Estimate the signal share of each node's series from two independent half-measurements Y_a and Y_b (for example
    the average delay of a random half of each day's flights, or a random half of each day's counts), each processed
    exactly like the full series Y_full.

    If the two halves share the same signal and have independent noise, their correlation r estimates the reliability
    of a half-measurement, and 2 r / (1 + r) that of the full measurement (Spearman-Brown). Noise that is shared by the
    two halves (for example bursts within a day) counts as signal, so the estimate is an upper bound on the signal share.

    Parameters:
        Y_a, Y_b, Y_full: (T, N) DataFrames or arrays.
        mask: optional (T, N) boolean array of the values to use (e.g. False on filled-in days).
    """
    cols = Y_full.columns if isinstance(Y_full, pd.DataFrame) else None
    a, b, f = (np.asarray(Z, dtype=float) for Z in (Y_a, Y_b, Y_full))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        a, b, f = (np.where(m, Z, np.nan) for Z in (a, b, f))
    ac, bc = a - np.nanmean(a, axis=0), b - np.nanmean(b, axis=0)
    r = np.nansum(ac * bc, axis=0) / np.sqrt(np.nansum(ac ** 2, axis=0) * np.nansum(bc ** 2, axis=0))
    full = np.clip(2 * r / (1 + r), 0, 1)
    var = np.nanvar(f, axis=0)
    return Reliability(pd.Series(r, index=cols), pd.Series(full, index=cols), float(np.sum(var * full) / np.sum(var)))


def comparison_table(Y, n_train: int, models: list, selected: str | None = None,
                     reliability: Reliability | None = None) -> pd.DataFrame:
    """
    One row per model: number of fitted coefficients, adjusted in-sample share of variance explained on the training
    period, out-of-sample share on the test period, and the time taken; the model selected by the sequential test is
    marked. If reliability is given, a last row shows the estimated signal share: the most any model could explain.
    """
    rows = {}
    for f in models:
        name = f.name + (" (selected)" if f.name == selected else "")
        rows[name] = {"coefficients": f.n_coef, "in-sample (adjusted)": f.insample_adjusted,
                      "out-of-sample": oos_r2(Y, f.forecasts, n_train), "seconds": f.seconds}
    table = pd.DataFrame.from_dict(rows, orient="index")
    if reliability is not None:
        table.loc["ceiling: signal share (split-half)"] = [np.nan, np.nan, reliability.pooled, np.nan]
    table.index.name = "model"
    return table


# ----------------------------------------------------------------------------------------------------------------------
# Tests of equal forecast accuracy, overall and by group of nodes
# ----------------------------------------------------------------------------------------------------------------------

def newey_west_t(d, lags: int | None = None) -> tuple[float, float]:
    """
    t statistic of the mean of the series d with a Newey-West (Bartlett kernel) long-run variance, and its two-sided
    normal p-value. The default number of lags is floor(4 (n / 100)^(2/9)). A series with zero variance gives t = 0, p = 1.
    """
    from scipy.stats import norm
    d = np.asarray(d, dtype=float)
    n = len(d)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    dc = d - d.mean()
    lrv = np.mean(dc ** 2) + 2 * sum((1 - l / (lags + 1)) * np.mean(dc[l:] * dc[:-l]) for l in range(1, lags + 1))
    if lrv <= 0:
        return 0.0, 1.0
    t = float(d.mean() / np.sqrt(lrv / n))
    return t, float(2 * norm.sf(abs(t)))


def diebold_mariano(loss_a, loss_b, lags: int | None = None) -> tuple[float, float]:
    """
    Diebold-Mariano test of equal expected loss of two forecasts, from their per-period losses (e.g. squared errors,
    summed over nodes). Returns (t, two-sided p); t > 0 means that forecast b has the smaller loss. With nested models
    the test is conservative (Clark & McCracken 2001); see clark_west.
    """
    return newey_west_t(np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float), lags)


def clark_west(y, f_small, f_big, lags: int | None = None) -> tuple[float, float]:
    """
    Clark-West (2007) test of equal predictive accuracy for nested models: the small model's squared error minus the large
    model's squared error adjusted for the noise of estimating the extra parameters,
        f_t = sum_i [ (y - f_small)^2 - ( (y - f_big)^2 - (f_small - f_big)^2 ) ],
    summed over the columns (nodes) of each period. Returns (t, one-sided p) for the alternative that the large model
    forecasts better (t > 0).
    """
    from scipy.stats import norm
    y, fs, fb = (np.asarray(z, dtype=float) for z in (y, f_small, f_big))
    f = (y - fs) ** 2 - ((y - fb) ** 2 - (fs - fb) ** 2)
    if f.ndim == 2:
        f = f.sum(axis=1)
    t, _ = newey_west_t(f, lags)
    return t, float(norm.sf(t))


def degree_groups(A, n_bins: int = 10, hub: bool = True, core: bool = True) -> dict:
    """
    Groups of nodes for a breakdown of forecast accuracy: degree classes of (nearly) equal size (ties broken by node
    order), the largest hub and its neighbours, and the nodes of the maximum K-core. Returns {name: array of node indices}.
    """
    import networkx as nx
    import scipy.sparse as sp
    A = sp.csr_array(A)
    deg = np.asarray(A.sum(axis=1)).ravel()
    ranks = pd.Series(deg).rank(method="first").to_numpy()
    classes = pd.qcut(ranks, n_bins, labels=False)
    groups = {}
    for c in range(n_bins):
        idx = np.flatnonzero(classes == c)
        groups[f"degree class {c + 1} ({deg[idx].min():.0f}-{deg[idx].max():.0f})"] = idx
    if hub:
        h = int(np.argmax(deg))
        groups[f"largest hub (degree {deg[h]:.0f})"] = np.array([h])
        groups["neighbours of the largest hub"] = np.sort(A[[h]].indices)
    if core:
        numbers = nx.core_number(nx.from_scipy_sparse_array(A))
        kmax = max(numbers.values())
        groups[f"max K-core (k = {kmax})"] = np.array(sorted(i for i, k in numbers.items() if k == kmax))
    groups["all nodes"] = np.arange(A.shape[0])
    return groups


def group_comparison(Y, f_small, f_big, n_train: int, groups: dict, lags: int | None = None) -> pd.DataFrame:
    """
    Compare two sets of one-step forecasts of the test period (Y[n_train:]) group by group: the out-of-sample share of
    variance explained by each (pooled over the group's nodes, against the training means), the gain of the large model
    in percentage points, the Diebold-Mariano and Clark-West tests on the group's per-period losses (summed over its
    nodes, so that correlation across nodes within a period is accounted for), and the share of the group's nodes whose
    mean squared error is smaller with the large model.
    """
    Y = np.asarray(Y, dtype=float)
    actual = Y[n_train:]
    mu = Y[:n_train].mean(axis=0)
    fs, fb = np.asarray(f_small, dtype=float), np.asarray(f_big, dtype=float)
    es, eb, e0 = (actual - fs) ** 2, (actual - fb) ** 2, (actual - mu) ** 2
    rows = {}
    for name, idx in groups.items():
        idx = np.asarray(idx)
        base = e0[:, idx].sum()
        r2s, r2b = 1 - es[:, idx].sum() / base, 1 - eb[:, idx].sum() / base
        dm_t, dm_p = diebold_mariano(es[:, idx].sum(axis=1), eb[:, idx].sum(axis=1), lags)
        cw_t, cw_p = clark_west(actual[:, idx], fs[:, idx], fb[:, idx], lags)
        rows[name] = {"nodes": len(idx), "R2 small": r2s, "R2 large": r2b, "gain (points)": 100 * (r2b - r2s),
                      "DM t": dm_t, "DM p": dm_p, "CW t": cw_t, "CW p (one-sided)": cw_p,
                      "share of nodes improved": float(np.mean(eb[:, idx].mean(axis=0) < es[:, idx].mean(axis=0)))}
    return pd.DataFrame.from_dict(rows, orient="index")
