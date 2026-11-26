import numpy as np
import pytest
import scipy.sparse as sp

from gnar.spectral import (average_spectrum, coherency, hn_bound, lead, ma_removal_gain, neighbour_mean, periodogram,
                           pooled_bound, simulate_ar1, split_half_signal_share)


def test_periodogram_frequencies_and_scale():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((101, 4))           # odd T: no Nyquist ordinate, so Parseval is exact on k = 1 .. 50
    I, f = periodogram(X)
    assert I.shape == (50, 4)
    np.testing.assert_allclose(f, np.arange(1, 51) / 101)
    np.testing.assert_allclose(2 * I.sum(axis=0) / 101, X.var(axis=0))


def test_periodogram_scale_and_average_spectrum():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 3)) * np.array([1.0, 2.0, 5.0])
    I, _ = periodogram(X)
    Is, _ = periodogram(X, scale=X.std(axis=0))
    np.testing.assert_allclose(Is, I / X.var(axis=0))
    S, _ = average_spectrum(X, X.var(axis=0))
    np.testing.assert_allclose(S, Is.mean(axis=1))


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.6])
def test_hn_bound_recovers_phi_squared(phi):
    rng = np.random.default_rng(2)
    I, _ = periodogram(simulate_ar1(phi, 365, 3000, rng))
    b = hn_bound(I)
    assert abs(b.mean() - phi ** 2) < 0.02
    S = (I / I.mean(axis=0)).mean(axis=1)
    assert abs(pooled_bound(S) - phi ** 2) < 0.02


def test_hn_bound_zero_ordinate_is_nan():
    I = np.ones((10, 2))
    I[3, 1] = 0.0
    b = hn_bound(I)
    assert np.isfinite(b[0]) and np.isnan(b[1])


def test_pooled_bound_flat_and_nonpositive():
    assert pooled_bound(np.ones(20)) == pytest.approx(0.0)
    assert np.isnan(pooled_bound(np.array([1.0, 0.0, 1.0])))


def test_ma_removal_gain():
    f = np.array([0.0, 1 / 91, 2 / 91, 0.5])
    g = ma_removal_gain(f, 91)
    assert g[0] == pytest.approx(0.0)
    assert g[1] == pytest.approx(1.0) and g[2] == pytest.approx(1.0)
    assert g[3] == pytest.approx((1 + 1 / 91) ** 2)


def test_coherency_lead_sign_and_same_time():
    rng = np.random.default_rng(3)
    T, n = 200, 4000
    m = simulate_ar1(0.2, T, n, rng)
    x = np.vstack([np.zeros((1, n)), 0.4 * m[:-1]]) + rng.standard_normal((T, n))   # m leads x by one step
    _, f = periodogram(m[:, :1])
    assert lead(coherency(x, m), f) > 0.3
    assert lead(coherency(m, x), f) < -0.3
    y = 0.5 * m + rng.standard_normal((T, n))                                         # same-time only
    C = coherency(y, m)
    assert abs(lead(C, f)) < 0.02
    corr = np.mean([np.corrcoef(y[:, i], m[:, i])[0, 1] for i in range(n)])
    assert C.real.mean() == pytest.approx(corr, abs=0.02)


def test_split_half_signal_share():
    rng = np.random.default_rng(4)
    T, n = 300, 2000
    signal = simulate_ar1(0.5, T, n, rng)
    noise_sd = 1.0                                   # each half: signal + noise with variance 2 (noise halves average)
    A = signal + np.sqrt(2) * noise_sd * rng.standard_normal((T, n))
    B = signal + np.sqrt(2) * noise_sd * rng.standard_normal((T, n))
    r = split_half_signal_share(A, B)
    _, f = periodogram(signal[:, :1])
    s_spec = 1 / np.abs(1 - 0.5 * np.exp(-2j * np.pi * f)) ** 2                    # AR(1) spectrum, unit innovations
    expected = s_spec / (s_spec + noise_sd ** 2)                                      # full measurement: noise var 1
    blocks = lambda v: v[:140].reshape(14, 10).mean(axis=1)                         # 10-frequency averages
    np.testing.assert_allclose(blocks(r), blocks(expected), atol=0.03)


def test_neighbour_mean():
    F = sp.csr_array(np.array([[0, 1, 3], [1, 0, 0], [0, 0, 0]], dtype=float))
    X = np.array([[1.0, 2.0, 4.0], [0.0, 1.0, 3.0]])
    M, d = neighbour_mean(X, F)
    np.testing.assert_allclose(d, [4, 1, 0])
    np.testing.assert_allclose(M[:, 0], [(2 + 12) / 4, (1 + 9) / 4])
    np.testing.assert_allclose(M[:, 1], X[:, 0])
    assert np.isnan(M[:, 2]).all()
