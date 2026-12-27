"""Risk measures and an exact portfolio solver.

Every measure here is convex and positively homogeneous in the portfolio weights, so
risk(w) equals the maximum of g'w over a set of subgradients g. The solver uses this:
it solves a sequence of small linear programs, adding one cut g'w at a time, until the
risk of the current solution agrees with the linear model to a relative tolerance.

Measures (x = portfolio returns in the estimation window)
  vol          sample standard deviation
  mad          H = E|x - median(x)|, mean absolute deviation about the median
  mad_tail     H (1 + T_M); equals half the gap between the means of the top and bottom quarters.
               T_M is the MAD-based kurtosis of Pinsky and Klawansky (2023). T_M + 1 is Hogg's
               (1974) tail ratio with 25% tails.
  lscale       second sample L-moment (half of Gini's mean difference)
  lscale_tail  l2 + theta l4, with the largest theta <= 2/3 that keeps the measure convex
  cvar         mean minus the average of the worst 5% of returns
"""
import highspy
import numpy as np
from scipy.stats import norm

MEASURES = ["vol", "mad", "mad_tail", "lscale", "lscale_tail", "cvar"]
_L_KURTOSIS_NORMAL = 0.122602


def _tail_mean_normal(p):
    return norm.pdf(norm.ppf(p)) / p


# value of each measure for a standard normal distribution
NORMAL_VALUE = {
    "vol": 1.0,
    "mad": np.sqrt(2 / np.pi),
    "mad_tail": _tail_mean_normal(0.25),
    "lscale": 1 / np.sqrt(np.pi),
    "lscale_tail": (1 + 2 / 3 * _L_KURTOSIS_NORMAL) / np.sqrt(np.pi),
    "cvar": _tail_mean_normal(0.05),
}


def _block_mean(n, a, b):
    """Weights on sorted data that average the part of the sample between quantiles a and b."""
    edges = np.arange(n + 1) / n
    return np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0, None) / (b - a)


def order_weights(measure, n):
    """Weights c such that the measure equals c'(sorted sample), smallest value first."""
    if measure == "mad":
        return (_block_mean(n, 0.5, 1) - _block_mean(n, 0, 0.5)) / 2
    if measure == "mad_tail":
        return (_block_mean(n, 0.75, 1) - _block_mean(n, 0, 0.25)) / 2
    if measure == "cvar":
        return np.ones(n) / n - _block_mean(n, 0, 0.05)
    i = np.arange(n)
    b0 = np.ones(n) / n
    b1 = i / (n * (n - 1))
    b2 = i * (i - 1) / (n * (n - 1) * (n - 2))
    b3 = i * (i - 1) * (i - 2) / (n * (n - 1.0) * (n - 2) * (n - 3))
    l2 = 2 * b1 - b0
    if measure == "lscale":
        return l2
    if measure == "lscale_tail":
        l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
        d2, d4 = np.diff(l2), np.diff(l4)
        falling = d4 < 0
        theta = min(2 / 3, (d2[falling] / -d4[falling]).min())
        return l2 + theta * l4
    raise ValueError(f"unknown measure: {measure}")


_cache = {}


def risk_and_gradient(measure, returns, w, cov=None):
    """Value of the measure and one subgradient with respect to the weights w."""
    if measure == "vol":
        if cov is None:
            cov = np.atleast_2d(np.cov(returns, rowvar=False))
        s = np.sqrt(max(w @ cov @ w, 0))
        return s, (cov @ w / s if s > 1e-15 else 0 * w)
    key = (measure, len(returns))
    if key not in _cache:
        _cache[key] = order_weights(*key)
    order = np.argsort(returns @ w, kind="stable")
    g = _cache[key] @ returns[order]
    return g @ w, g


def risk(measure, x):
    """Value of the measure for one return series."""
    return risk_and_gradient(measure, np.asarray(x, float)[:, None], np.ones(1))[0]


def t_m(x):
    """MAD-based kurtosis T_M."""
    return risk("mad_tail", x) / risk("mad", x) - 1


def a_m(x):
    """MAD-based skewness A_M = (mean - median) / H. Reported, not optimized."""
    return (np.mean(x) - np.median(x)) / risk("mad", x)


def optimize(measure, returns, budget=None, cap=1.0, tol=1e-6, max_iter=400):
    """Long-only weights with an upper bound `cap` per asset.

    budget=None   minimum risk, fully invested
    budget=b      maximum mean return with risk <= b; the rest is held in cash, so pass
                  returns in excess of the cash rate

    Returns (weights, converged).
    """
    n = returns.shape[1]
    mean = returns.mean(0)
    cov = np.cov(returns, rowvar=False) if measure == "vol" else None
    lp = highspy.Highs()
    lp.setOptionValue("output_flag", False)
    lp.setOptionValue("threads", 1)
    inf = highspy.kHighsInf
    assets = np.arange(n, dtype=np.int32)
    if budget is not None:
        scale = 1 / budget
        for j in range(n):
            lp.addVar(0, cap)
            lp.changeColCost(j, -mean[j] * 1e4)
        lp.addRow(-inf, 1, n, assets, np.ones(n))
    else:
        scale = 1 / returns.std()
        for _ in range(n):
            lp.addVar(0, cap)
        lp.addVar(0, inf)  # upper bound on risk, to be minimized
        lp.changeColCost(n, 1.0)
        lp.addRow(1, 1, n, assets, np.ones(n))
        assets_and_bound = np.arange(n + 1, dtype=np.int32)
    for _ in range(max_iter):
        lp.run()
        sol = np.array(lp.getSolution().col_value)
        w = np.clip(sol[:n], 0, cap)
        r, g = risk_and_gradient(measure, returns, w, cov)
        r, g = r * scale, g * scale
        if budget is not None:
            if r <= 1 + tol:
                return w, True
            lp.addRow(-inf, 1, n, assets, g)
        else:
            if r <= sol[n] * (1 + tol) + 1e-12:
                return w, True
            lp.addRow(-inf, 0, n + 1, assets_and_bound, np.append(g, -1.0))
    return w, False
