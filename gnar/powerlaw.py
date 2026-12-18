"""
Is a degree distribution a power law, or merely heavy-tailed?

Tests for one degree sequence, in the Clauset-Shalizi-Newman framework (SIAM Review 51, 2009) with two additions that
matter on large graphs:

- the alternatives that contain the power law as a limiting case (log-normal, stretched exponential, power law with an
  exponential cut-off) are compared with a one-sided nested likelihood-ratio test instead of Vuong's test. On a tail the
  log-normal is a power law times exp(-c ln^2 d) with c = 1 / (2 sigma^2) >= 0, so the power law is its boundary case
  c -> 0; when the data have no curvature the fitted log-normal collapses onto the power law, the pointwise likelihood
  differences lose their variance, and Vuong's z becomes large for a negligible gain. Twice the gain is referred instead
  to a 50:50 mixture of 0 and chi2(1);
- `detectable` measures the power of that comparison: the share of log-normal tails of the observed length and range
  that it would flag. If an ordinary log-normal would rarely be caught, a clean comparison proves nothing.

Everything works on the degree histogram (v = distinct degrees >= 1 in increasing order, c = number of nodes with each
degree), so graphs with millions of nodes stay cheap.

    pl_fit      discrete maximum likelihood for the exponent at every candidate d_min; keep the d_min with the smallest
                Kolmogorov-Smirnov distance.
    pl_gof      semi-parametric bootstrap p-value for the pure power law (p >= 0.1: not rejected).
    compare     likelihood-ratio comparisons with the alternatives on the same tail.
    drift       exponent refitted at fixed, increasing thresholds (a steady rise is log-normal-like curvature).
    detectable  power of the log-normal comparison for a tail of this length.
    analyse     all of the above for one degree sequence; report formats the result.

The exponent gamma is that of the degree density, P(d) ~ d^(-gamma). Adapted from a stand-alone module written for this
project (December 2026); the numerical procedures are unchanged.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import zeta
from scipy.stats import chi2, norm


def hist(degrees) -> tuple[np.ndarray, np.ndarray]:
    """Histogram (v, c) of the degrees >= 1 (isolated nodes are dropped), as floats."""
    x = np.asarray(degrees)
    x = x[x >= 1].astype(np.int64)
    v, c = np.unique(x, return_counts=True)
    return v.astype(np.float64), c.astype(np.float64)


# ---------------------------------------------------------------------------------------------------- power-law fit

def pl_mle(v, c, d_min) -> tuple[float, float]:
    """Exact discrete maximum-likelihood exponent on the tail (v >= d_min), and its log-likelihood."""
    n, s = c.sum(), float((c * np.log(v)).sum())
    nll = lambda a: n * np.log(zeta(a, d_min)) + a * s
    r = minimize_scalar(nll, bounds=(1.0001, 25.0), method="bounded", options={"xatol": 1e-7})
    return float(r.x), float(-r.fun)


def pl_ks(v, c, d_min, gamma) -> float:
    """Kolmogorov-Smirnov distance between the empirical and the fitted CDF, over every integer >= d_min."""
    cdf = np.cumsum(c) / c.sum()
    z0 = zeta(gamma, d_min)
    d = np.abs(cdf - (1.0 - zeta(gamma, v + 1.0) / z0)).max()                    # at the observed degrees
    if len(v) > 1:                                                               # just below the next one
        d = max(d, np.abs(cdf[:-1] - (1.0 - zeta(gamma, v[1:]) / z0)).max())
    if v[0] > d_min:
        d = max(d, 1.0 - zeta(gamma, v[0]) / z0)
    return float(d)


def _candidates(v, max_candidates):
    cand = v[:-1] if len(v) > 1 else v
    if max_candidates and len(cand) > max_candidates:                            # thin on a log grid
        grid = np.geomspace(cand[0], cand[-1], max_candidates)
        cand = np.unique(cand[np.searchsorted(cand, grid).clip(0, len(cand) - 1)])
    return cand


def pl_fit(v, c, max_candidates: int | None = None, d_min: float | None = None) -> dict:
    """
    Clauset-Shalizi-Newman fit on the histogram (v, c): the d_min with the smallest KS distance and its exponent.

    Parameters:
        v, c: Histogram from hist().
        max_candidates (int or None): Thin the d_min scan to this many values on a log grid (for large graphs).
        d_min (float or None): Fit at this fixed cut-off instead of scanning.

    Returns:
        dict with d_min, gamma, ks, n_tail, n and gamma_se = (gamma - 1) / sqrt(n_tail).
    """
    best = None
    for cut in ([float(d_min)] if d_min is not None else _candidates(v, max_candidates)):
        m = v >= cut
        g, _ = pl_mle(v[m], c[m], cut)
        dist = pl_ks(v[m], c[m], cut, g)
        if best is None or dist < best["ks"]:
            best = {"d_min": int(cut), "gamma": g, "ks": dist, "n_tail": int(c[m].sum())}
    best["n"] = int(c.sum())
    best["gamma_se"] = (best["gamma"] - 1.0) / np.sqrt(best["n_tail"])
    return best


_TABLE: dict = {}


def pl_sample(gamma: float, d_min: int, size: int, rng) -> np.ndarray:
    """Exact draws from the discrete power law on d >= d_min (table look-up, continuous approximation in the far tail)."""
    key = (round(float(gamma), 12), int(d_min))
    if key not in _TABLE:
        _TABLE.clear()
        top = int(min(max(d_min * 5000, 500_000), 5_000_000))
        grid = np.arange(d_min, top + 1, dtype=np.float64)
        _TABLE[key] = (top, grid, zeta(gamma, grid) / zeta(gamma, d_min))         # P(D >= d)
    top, grid, sf = _TABLE[key]
    u = 1.0 - rng.random(size)                                                   # in (0, 1]
    out = grid[(np.searchsorted(-sf, -u, side="right") - 1).clip(0, len(grid) - 1)]
    far = u < sf[-1]
    if far.any():
        out[far] = np.floor((top - 0.5) * (u[far] / sf[-1]) ** (-1.0 / (gamma - 1.0)) + 0.5)
    return out


def pl_gof(v, c, fit: dict, B: int = 1000, seed: int = 0, max_candidates: int | None = None) -> float:
    """Bootstrap p-value of the pure power law: the share of synthetic data sets (power-law tail with the fitted
    exponent, empirical body below d_min), refitted from scratch, whose KS distance is at least the observed one."""
    rng = np.random.default_rng(seed)
    n, body = int(c.sum()), v < fit["d_min"]
    vb = v[body]
    pb = c[body] / c[body].sum() if body.any() else None
    worse = 0
    for _ in range(B):
        nt = rng.binomial(n, fit["n_tail"] / n) if body.any() else n
        sv, sc = np.unique(pl_sample(fit["gamma"], fit["d_min"], nt, rng), return_counts=True)
        if n - nt > 0:
            bc = rng.multinomial(n - nt, pb)
            sv, sc = np.concatenate([vb[bc > 0], sv]), np.concatenate([bc[bc > 0], sc])
        worse += pl_fit(sv, sc.astype(np.float64), max_candidates)["ks"] >= fit["ks"]
    return worse / B


# ---------------------------------------------------------------------------------------- alternatives on the same tail
# Each ll_* returns the log-probability of every distinct degree, conditional on d >= d_min.

def ll_powerlaw(v, gamma, d_min):
    return -gamma * np.log(v) - np.log(zeta(gamma, d_min))


def ll_lognormal(v, mu, sigma, d_min):
    """Continuous log-normal binned to the integers, [d - 0.5, d + 0.5)."""
    a, b = (np.log(v - 0.5) - mu) / sigma, (np.log(v + 0.5) - mu) / sigma
    la, lb = norm.logsf(a), norm.logsf(b)
    return la + np.log1p(-np.exp(lb - la)) - norm.logsf((np.log(d_min - 0.5) - mu) / sigma)


def ll_exponential(v, lam, d_min):
    return np.log1p(-np.exp(-lam)) - lam * (v - d_min)


def ll_strexp(v, lam, beta, d_min):
    """Survival function exp(-lam * d**beta), binned to the integers."""
    lo, hi, base = (v - 0.5) ** beta, (v + 0.5) ** beta, (d_min - 0.5) ** beta
    return -lam * (lo - base) + np.log1p(-np.exp(-lam * (hi - lo)))


def _logz_cutoff(gamma, lam, d_min):
    """log of sum_{d >= d_min} d**-gamma * exp(-lam * d): explicit sum, then an integral beyond the table."""
    top = int(min(d_min + 45.0 / lam, 200_000))
    d = np.arange(d_min, top + 1, dtype=np.float64)
    z = np.sum(d ** (-gamma) * np.exp(-lam * (d - d_min)))
    if d_min + 45.0 / lam > top:
        z += float(mp.gammainc(1 - gamma, lam * (top + 0.5)) * mp.mpf(lam) ** (gamma - 1) * mp.exp(lam * d_min))
    return np.log(z) - lam * d_min


def ll_cutoff(v, gamma, lam, d_min):
    return -gamma * np.log(v) - lam * v - _logz_cutoff(gamma, lam, d_min)


def _best(f, starts, maxfev=8000):
    best = None
    for s in starts:
        with np.errstate(all="ignore"):
            r = minimize(f, s, method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": maxfev, "maxfev": maxfev})
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    return best.x


def fit_lognormal(v, c, d_min, starts=None) -> dict:
    """Maximum-likelihood binned log-normal on the tail; the far-left starts let it slide towards the power-law limit
    (mu -> -inf, sigma -> inf)."""
    n, lv = c.sum(), np.log(v)
    m0 = (c * lv).sum() / n
    s0 = np.sqrt((c * (lv - m0) ** 2).sum() / n)
    f = lambda p: -(c * ll_lognormal(v, p[0], np.exp(p[1]), d_min)).sum()
    starts = starts or [(m0, np.log(s0 + 0.1)), (np.log(d_min), 0.0), (0.0, np.log(2.0)),
                        (-5.0, np.log(3.0)), (-20.0, np.log(5.0)), (-100.0, np.log(8.0))]
    mu, ls = _best(f, starts)
    return {"mu": float(mu), "sigma": float(np.exp(ls))}


def fit_exponential(v, c, d_min) -> dict:
    mean = (c * v).sum() / c.sum()
    return {"lam": float(np.log1p(1.0 / (mean - d_min))) if mean > d_min else 50.0}


def fit_strexp(v, c, d_min) -> dict:
    mean = (c * v).sum() / c.sum()
    f = lambda p: -(c * ll_strexp(v, np.exp(p[0]), np.exp(p[1]), d_min)).sum()
    ll, lb = _best(f, [(np.log(1.0 / mean), 0.0), (0.0, np.log(0.3)), (np.log(0.1), np.log(0.5)),
                       (np.log(2.0), np.log(0.1))])
    return {"lam": float(np.exp(ll)), "beta": float(np.exp(lb))}


def fit_cutoff(v, c, d_min, gamma0) -> dict:
    n, s1, s2 = c.sum(), (c * np.log(v)).sum(), (c * v).sum()
    f = lambda p: p[0] * s1 + np.exp(p[1]) * s2 + n * _logz_cutoff(p[0], np.exp(p[1]), d_min)
    g, ll = _best(f, [(gamma0, np.log(1e-4)), (max(gamma0 - 0.5, 0.5), np.log(n / s2)),
                      (1.0, np.log(10.0 / v.max()))], maxfev=1500)
    return {"gamma": float(g), "lam": float(np.exp(ll))}


def vuong(c, ll1, ll2) -> tuple[float, float, float]:
    """Log-likelihood ratio R (model 1 minus model 2), Vuong's z and its two-sided p-value."""
    d, n = ll1 - ll2, c.sum()
    r = float((c * d).sum())
    sd = np.sqrt((c * (d - r / n) ** 2).sum() / n)
    z = r / (sd * np.sqrt(n)) if sd > 0 else 0.0
    return r, float(z), float(2 * norm.sf(abs(z)))


def one_sided_p(gain: float) -> float:
    """
    p-value of a likelihood-ratio test whose extra parameter cannot be negative: under the power law, twice the
    log-likelihood gain of a nested alternative is 0 half of the time and chi2(1) otherwise. A gain <= 0 gives p = 1.
    """
    return float(0.5 * chi2.sf(2.0 * gain, 1)) if gain > 0 else 1.0


def compare(v, c, fit: dict) -> dict:
    """
    Alternatives on the tail d >= d_min, with R = loglik(power law) - loglik(alternative). Log-normal, stretched
    exponential and cut-off are nested (one-sided test; Vuong's z and p kept for reference only); the plain exponential
    is not (Vuong's test). Each entry holds the fitted parameters, R, p and a verdict.
    """
    d0 = fit["d_min"]
    m = v >= d0
    v, c = v[m], c[m]
    llp = ll_powerlaw(v, fit["gamma"], d0)
    out = {}

    def nested(name, par, ll):
        r, z, pv = vuong(c, llp, ll)
        p = one_sided_p(-r)
        out[name] = {**par, "R": r, "p": p, "vuong_z": z, "vuong_p": pv,
                     "verdict": name if p < 0.1 else "inconclusive"}

    par = fit_lognormal(v, c, d0)
    nested("lognormal", par, ll_lognormal(v, par["mu"], par["sigma"], d0))
    local = lambda x: float(1.0 + (np.log(x) - par["mu"]) / par["sigma"] ** 2)  # log-log slope of the fitted density
    out["lognormal"].update(local_exponent_at_d_min=local(d0), local_exponent_at_d_max=local(v[-1]))

    par = fit_strexp(v, c, d0)
    nested("stretched_exponential", par, ll_strexp(v, par["lam"], par["beta"], d0))

    par = fit_cutoff(v, c, d0, fit["gamma"])
    nested("cutoff", par, ll_cutoff(v, par["gamma"], par["lam"], d0))

    par = fit_exponential(v, c, d0)
    r, z, p = vuong(c, llp, ll_exponential(v, par["lam"], d0))
    out["exponential"] = {**par, "R": r, "p": p, "vuong_z": z, "vuong_p": p,
                          "verdict": "inconclusive" if p >= 0.1 else ("power law" if r > 0 else "exponential")}
    return out


# ------------------------------------------------------------------------------------------------- two diagnostics

def drift(v, c, thresholds=None, min_tail: int = 50) -> list[dict]:
    """Exponent refitted at fixed thresholds (25 on a log grid by default), with at least min_tail nodes above each.
    A power-law tail stays flat within its standard errors; a log-normal climbs."""
    if thresholds is None:
        thresholds = np.unique(np.round(np.geomspace(v[0], v[-1], 25)))
    rows = []
    for cut in thresholds:
        m = v >= cut
        nt = c[m].sum()
        if nt < min_tail or m.sum() < 2:
            continue
        g, _ = pl_mle(v[m], c[m], float(cut))
        rows.append({"d": int(cut), "n_tail": int(nt), "gamma": g, "se": (g - 1.0) / np.sqrt(nt)})
    return rows


def detectable(v, c, fit: dict, sigmas=(1.5, 2.0, 3.0), reps: int = 100, seed: int = 0) -> dict:
    """
    Power of the log-normal comparison for a tail of this length and range. For each sigma (sd of ln d), draws tails
    of the observed length from a log-normal whose local exponent equals the fitted gamma at the geometric middle of
    [d_min, d_max], and returns the share of draws in which the comparison would call the log-normal.
    """
    rng = np.random.default_rng(seed)
    d0, g, n = fit["d_min"], fit["gamma"], fit["n_tail"]
    out = {}
    for sigma in sigmas:
        mu = 0.5 * np.log(d0 * v[-1]) - (g - 1.0) * sigma ** 2
        a = (np.log(d0 - 0.5) - mu) / sigma
        flagged = 0
        for _ in range(reps):
            zs = norm.isf((1.0 - rng.random(n)) * norm.sf(a))                    # normal draws above a
            sv, sc = np.unique(np.maximum(np.floor(np.exp(mu + sigma * zs) + 0.5), d0), return_counts=True)
            sc = sc.astype(np.float64)
            gs, _ = pl_mle(sv, sc, d0)
            par = fit_lognormal(sv, sc, d0, starts=[(mu, np.log(sigma)), (-20.0, np.log(5.0))])
            gain = float((sc * (ll_lognormal(sv, par["mu"], par["sigma"], d0) - ll_powerlaw(sv, gs, d0))).sum())
            flagged += one_sided_p(gain) < 0.1
        out[str(sigma)] = flagged / reps
    return out


# ---------------------------------------------------------------------------------- everything for one degree sequence

def analyse(name: str, degrees, B: int = 1000, max_candidates: int | None = None, seed: int = 0,
            sigmas=(1.5, 2.0, 3.0), reps: int = 100, verbose: bool = True) -> dict:
    """
    Fit, bootstrap goodness of fit, comparisons, drift and power for one degree sequence. Use B = 1000 up to about
    1e5 nodes and B = 200 with max_candidates = 150 beyond.

    Returns:
        dict with the pl_fit fields, p_gof, d_max, alternatives (compare), drift and detectable; verdicts() turns it
        into the four verdicts.
    """
    v, c = hist(degrees)
    fit = pl_fit(v, c, max_candidates)
    fit["p_gof"] = pl_gof(v, c, fit, B, seed, max_candidates)
    out = {"name": name, **fit, "d_max": int(v[-1]), "bootstrap": B, "max_candidates": max_candidates,
           "alternatives": compare(v, c, fit), "drift": drift(v, c),
           "detectable": detectable(v, c, fit, sigmas, reps, seed)}
    if verbose:
        print(report(out))
    return out


def verdicts(o: dict, p_cut: float = 0.1, min_tail: int = 50, power_cut: float = 0.8) -> dict:
    """
    The verdicts for one analyse() result:
      strict:     'passes' if the bootstrap p >= p_cut with at least min_tail nodes in the tail, else 'rejected';
      lognormal:  'found' if its one-sided p < p_cut; 'ruled out' if not and a sigma = 2 log-normal would be flagged
                  in at least power_cut of the samples; otherwise 'cannot tell'.
    """
    strict = "passes" if o["p_gof"] >= p_cut and o["n_tail"] >= min_tail else "rejected"
    ln = o["alternatives"]["lognormal"]
    if ln["p"] < p_cut:
        lognormal = "found"
    elif o["detectable"].get("2.0", 0.0) >= power_cut:
        lognormal = "ruled out"
    else:
        lognormal = "cannot tell"
    return {"strict power law": strict, "log-normal": lognormal}


def report(o: dict) -> str:
    """Plain-text report of one analyse() result."""
    ln = o["alternatives"]["lognormal"]
    lines = [
        f"{o['name']}: n={o['n']}  d_max={o['d_max']}",
        f"  fit        d_min={o['d_min']}  n_tail={o['n_tail']} ({o['n_tail'] / o['n']:.1%})  "
        f"gamma={o['gamma']:.3f} +- {o['gamma_se']:.3f}  KS={o['ks']:.4f}",
        f"  pure power law, bootstrap p = {o['p_gof']:.3f} ({o['bootstrap']} replicates)",
    ]
    for alt, a in o["alternatives"].items():
        kind = "Vuong" if alt == "exponential" else "one-sided"
        lines.append(f"  vs {alt:<22} R={a['R']:+12.3f}  {kind} p={a['p']:.3g}  -> {a['verdict']}")
    lines.append(f"  best log-normal: mu={ln['mu']:.3g} sigma={ln['sigma']:.3g}; local exponent "
                 f"{ln['local_exponent_at_d_min']:.2f} at d_min, {ln['local_exponent_at_d_max']:.2f} at d_max")
    lines.append("  exponent by threshold: " + "; ".join(f"d>={r['d']}: {r['gamma']:.2f} (n={r['n_tail']})"
                                                         for r in o["drift"]))
    lines.append("  a log-normal would be flagged in " + ", ".join(
        f"{share:.0%} of samples (sigma {s})" for s, share in o["detectable"].items()))
    return "\n".join(lines)
