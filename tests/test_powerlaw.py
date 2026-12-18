import numpy as np
import pytest

from gnar.powerlaw import (analyse, compare, drift, hist, one_sided_p, pl_fit, pl_gof, pl_sample, verdicts)


@pytest.fixture(scope="module")
def synthetic():
    """Reference sample: a gamma = 2.7 power-law tail above 4 (3000 nodes) with a uniform body on 1..3 (2000 nodes)."""
    rng = np.random.default_rng(1)
    return np.concatenate([pl_sample(2.7, 4, 3000, rng), rng.integers(1, 4, 2000)])


@pytest.fixture(scope="module")
def lognormal_degrees():
    rng = np.random.default_rng(2)
    return np.maximum(np.floor(np.exp(rng.normal(1.0, 1.2, 20_000)) + 0.5), 1)


def test_reference_fit(synthetic):
    # reference numbers of the module this was adapted from
    v, c = hist(synthetic)
    fit = pl_fit(v, c)
    assert fit["d_min"] == 4 and fit["n_tail"] == 3000
    assert fit["gamma"] == pytest.approx(2.727, abs=5e-4)
    assert compare(v, c, fit)["lognormal"]["R"] == pytest.approx(-0.140, abs=5e-3)


def test_pl_sample_recovers_exponent():
    rng = np.random.default_rng(0)
    x = pl_sample(2.5, 10, 50_000, rng)
    v, c = hist(x)
    assert x.min() >= 10
    assert pl_fit(v, c, d_min=10)["gamma"] == pytest.approx(2.5, abs=0.03)


def test_power_law_not_rejected(synthetic):
    v, c = hist(synthetic)
    fit = pl_fit(v, c)
    assert pl_gof(v, c, fit, B=50, seed=11) >= 0.1


def test_lognormal_is_found(lognormal_degrees):
    v, c = hist(lognormal_degrees)
    fit = pl_fit(v, c, max_candidates=60)
    alt = compare(v, c, fit)
    assert alt["lognormal"]["R"] < 0
    assert alt["lognormal"]["verdict"] == "lognormal"


def test_one_sided_p():
    assert one_sided_p(0.0) == 1.0
    assert one_sided_p(-3.0) == 1.0
    assert one_sided_p(1.3528) == pytest.approx(0.05, abs=1e-3)      # 2 x gain = 2.7055: chi2(1) upper 10%, halved


def test_drift_flat_on_power_law_and_rising_on_lognormal(synthetic, lognormal_degrees):
    flat = [r["gamma"] for r in drift(*hist(synthetic)) if r["d"] >= 4]
    assert max(flat) - min(flat) < 0.4
    rising = [r["gamma"] for r in drift(*hist(lognormal_degrees)) if r["d"] >= 3]
    assert rising[-1] - rising[0] > 1.0


def test_analyse_and_verdicts(synthetic):
    o = analyse("synthetic", synthetic, B=20, reps=10, seed=11, verbose=False)
    assert set(o) >= {"d_min", "gamma", "p_gof", "alternatives", "drift", "detectable"}
    v = verdicts(o)
    assert v["strict power law"] == "passes"
    assert v["log-normal"] == "ruled out"
    assert verdicts({**o, "p_gof": 0.01})["strict power law"] == "rejected"
    assert verdicts({**o, "detectable": {"2.0": 0.5}})["log-normal"] == "cannot tell"
