"""
Fourier tools for panels of time series (T time points x N nodes): periodograms, the Kolmogorov-Szego bound on linear
predictability, frequency-resolved split-half signal shares, and pooled coherency between nodes and their neighbours.

All functions work on the Fourier frequencies k / T, k = 1 .. (T - 1) // 2: the zero frequency (the mean) and, for even
T, the Nyquist frequency are left out, so that every periodogram ordinate is approximately the spectrum times an
independent exponential variable.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

EULER = 0.5772156649015329       # -E[log of a standard exponential variable]

__all__ = ["EULER", "fourier_coefficients", "periodogram", "average_spectrum", "hn_bound", "pooled_bound",
           "ma_removal_gain", "simulate_ar1", "coherency", "lead", "split_half_signal_share", "neighbour_mean"]


def fourier_coefficients(X, scale=None) -> np.ndarray:
    """
    Discrete Fourier transform of every column of X (T x N) at the Fourier frequencies k / T, k = 1 .. (T - 1) // 2,
    after removing each column's mean and, if given, dividing it by `scale` (one value per column).
    """
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0)
    if scale is not None:
        X = X / np.asarray(scale, dtype=float)
    K = (X.shape[0] - 1) // 2
    return np.fft.rfft(X, axis=0)[1:K + 1]


def periodogram(X, scale=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Periodogram of every column of X (T x N), scaled so that its average over all T frequencies is the column's
    variance. Returns (I, freqs): I is ((T - 1) // 2 x N), freqs in cycles per time step.
    """
    T = np.asarray(X).shape[0]
    I = np.abs(fourier_coefficients(X, scale)) ** 2 / T
    return I, np.arange(1, I.shape[0] + 1) / T


def average_spectrum(X, scale) -> tuple[np.ndarray, np.ndarray]:
    """Average over columns of the periodograms, each divided by `scale` (one value per column, e.g. its variance)."""
    I, f = periodogram(X)
    return (I / np.asarray(scale, dtype=float)).mean(axis=1), f


def hn_bound(I) -> np.ndarray:
    """
    Kolmogorov-Szego bound on the share of variance predictable from a series' own past by a linear predictor,
    1 - (geometric mean of the spectrum) / (arithmetic mean), for every column of a periodogram I. The geometric mean is
    estimated by Hannan-Nicholls: exp(mean log-periodogram + Euler's constant). Columns with a zero ordinate give NaN.

    A single estimate is noisy (standard deviation about 0.085 for T = 180) and slightly conservative (about 1-1.5
    points low for T = 180); only averages over many series should be interpreted.
    """
    I = np.asarray(I, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        logI = np.log(I)
        out = 1 - np.exp(logI.mean(axis=0) + EULER) / I.mean(axis=0)
    out = np.atleast_1d(out)
    out[~np.isfinite(logI).all(axis=0).reshape(out.shape)] = np.nan
    return out


def pooled_bound(S) -> float:
    """The same bound for an already precise spectrum S (e.g. averaged over many series): no bias correction.
    NaN if any ordinate is not positive."""
    S = np.asarray(S, dtype=float)
    if not np.all(S > 0):
        return np.nan
    return float(1 - np.exp(np.log(S).mean()) / S.mean())


def ma_removal_gain(f, window: int) -> np.ndarray:
    """Squared gain of "subtract a centred moving average of `window` steps" at frequencies f (cycles per step), for an
    infinitely long series."""
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.sin(np.pi * window * f) / (window * np.sin(np.pi * f))
    H = np.where(np.isclose(np.sin(np.pi * f), 0), 1.0, H)
    return (1 - H) ** 2


def simulate_ar1(phi: float, T: int, n: int, rng: np.random.Generator, burn: int = 200) -> np.ndarray:
    """n independent stationary AR(1) series of length T with coefficient phi and unit innovation variance (T x n)."""
    e = rng.standard_normal((T + burn, n))
    x = np.empty_like(e)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, T + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


def coherency(X, M) -> np.ndarray:
    """
    Pooled coherency of the columns of X with the corresponding columns of M (same shape), at each Fourier frequency:
        C(w) = sum_i X_i(w) conj(M_i(w)) / sqrt(sum_i |X_i(w)|^2 sum_i |M_i(w)|^2),
    with every column standardised first (so that each pair weighs equally). The real part measures moving together at
    the same time (its average over frequencies is the pooled same-time correlation); the imaginary part is negative
    when M leads X.
    """
    X, M = np.asarray(X, dtype=float), np.asarray(M, dtype=float)
    FX = fourier_coefficients(X, X.std(axis=0))
    FM = fourier_coefficients(M, M.std(axis=0))
    return (FX * FM.conj()).sum(axis=1) / np.sqrt((np.abs(FX) ** 2).sum(axis=1) * (np.abs(FM) ** 2).sum(axis=1))


def lead(C, freqs) -> float:
    """
    One-number summary of the imaginary part of a coherency C at frequencies freqs (cycles per step):
    -2 * mean(Im C(w) sin(2 pi f)), approximately corr(x_t, m_{t-1}) - corr(x_t, m_{t+1}). Positive when M leads X.
    """
    return float(-2 * np.mean(np.asarray(C).imag * np.sin(2 * np.pi * np.asarray(freqs))))


def split_half_signal_share(A, B) -> np.ndarray:
    """
    Signal share at each Fourier frequency from two independent half-measurements A and B (T x N, each processed like
    the full series): the pooled correlation of their Fourier coefficients,
        r_half(w) = sum_i Re(A_i(w) conj(B_i(w))) / sqrt(sum_i |A_i(w)|^2 sum_i |B_i(w)|^2),
    corrected to the full measurement with the Spearman-Brown formula 2 r / (1 + r). Columns are not standardised, so
    they weigh by their variance (standardising lets nearly constant columns dominate). Noise shared by the halves
    counts as signal.
    """
    FA, FB = fourier_coefficients(A), fourier_coefficients(B)
    r = (FA * FB.conj()).real.sum(axis=1) / np.sqrt((np.abs(FA) ** 2).sum(axis=1) * (np.abs(FB) ** 2).sum(axis=1))
    return 2 * r / (1 + r)


def neighbour_mean(X, F) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted average of each node's neighbours: column i of the result is sum_j F[i, j] X[:, j] / sum_j F[i, j], for a
    (possibly weighted, possibly directed) sparse or dense N x N matrix F and series X (T x N). Nodes without neighbours
    get NaN columns. Returns (M, row sums of F).
    """
    F = sp.csr_array(F, dtype=float)
    d = np.asarray(F.sum(axis=1)).ravel()
    Fn = sp.diags(np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)) @ F
    M = np.asarray((Fn @ np.asarray(X, dtype=float).T).T)
    M[:, d == 0] = np.nan
    return M, d
