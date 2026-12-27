"""Backtest: monthly target weights, drifting holdings, costs, and performance measures."""
import numpy as np

from risk_measures import NORMAL_VALUE, optimize, risk_and_gradient, t_m

DAYS = 252
DESIGNS = ["budget_normal", "budget_empirical", "min_risk"]


def month_starts(index):
    ym = np.asarray(index.year * 12 + index.month)
    return np.array([np.argmax(ym == m) for m in np.unique(ym)])


def first_starts(index, start):
    """Month starts on or after the date `start`."""
    s = month_starts(index)
    return s[index[s] >= start]


def target_weights(measure, returns, cash, index, window, start, cap, budget=0.10):
    """Weights for every month start from `start` on, using only the `window` days before it.

    Returns an array (design, month, asset) and the number of problems that did not converge.
    budget_normal     risk budget converted from volatility with normal-distribution constants
    budget_empirical  converted with the average ratio of the measure to volatility in the
                      equal-weighted portfolio, over all windows seen so far
    min_risk          fully invested minimum-risk portfolio
    """
    all_starts = month_starts(index)
    starts = first_starts(index, start)
    daily = budget / np.sqrt(DAYS)
    ew = returns.mean(1)

    def ratio(i):
        x = ew[i - window:i][:, None]
        cov = np.array([[x.var(ddof=1)]])
        return risk_and_gradient(measure, x, np.ones(1), cov)[0] / x.std(ddof=1)

    ratios = {i: ratio(i) for i in all_starts if i >= window}
    weights = np.zeros((len(DESIGNS), len(starts), returns.shape[1]))
    failed = 0
    for k, i in enumerate(starts):
        sample = returns[i - window:i] - cash[i - window:i, None]
        empirical = np.mean([v for j, v in ratios.items() if j <= i])
        for d, b in enumerate((daily * NORMAL_VALUE[measure], daily * empirical, None)):
            weights[d, k], ok = optimize(measure, sample, b, cap)
            failed += not ok
    return weights, failed


def run_schedule(weights, returns, cash, starts, every, offset, cost):
    """Daily returns when rebalancing every `every` months, first at month `offset`.

    Holdings drift between rebalancing dates. `cost` is charged per unit of risky-asset
    turnover, measured from the drifted holdings. The initial purchase is free.
    """
    first, n = starts[0], len(returns)
    out = np.empty(n - first)
    hold = np.zeros(returns.shape[1])
    in_cash, turnover = 1.0, 0.0
    dates = set(range(offset, len(starts), every)) | {0}
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else n
        charge = 0.0
        if k in dates:
            traded = np.abs(weights[k] - hold).sum() if k else 0.0
            turnover += traded
            charge = cost * traded
            hold, in_cash = weights[k].copy(), 1 - weights[k].sum()
        risky = np.cumprod(1 + returns[a:b], 0) * hold
        safe = np.cumprod(1 + cash[a:b]) * in_cash
        value = risky.sum(1) + safe
        r = value / np.r_[1, value[:-1]] - 1
        r[0] = (1 + r[0]) * (1 - charge) - 1
        out[a - first:b - first] = r
        hold, in_cash = risky[-1] / value[-1], safe[-1] / value[-1]
    return out, turnover / ((n - first) / DAYS)


def staggered(weights, returns, cash, starts, every, cost):
    """Capital split equally over all possible starting months, so no single month matters."""
    runs = [run_schedule(weights, returns, cash, starts, every, o, cost) for o in range(every)]
    value = np.cumprod(1 + np.array([r for r, _ in runs]), 1).mean(0)
    return value / np.r_[1, value[:-1]] - 1, np.mean([t for _, t in runs])


def performance(r, cash):
    value = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1, value])[1:]
    excess = r - cash
    ordered = np.sort(r)
    return {
        "final_value": value[-1] * 100,
        "cagr_pct": (value[-1] ** (DAYS / len(r)) - 1) * 100,
        "vol_pct": r.std() * np.sqrt(DAYS) * 100,
        "sharpe": excess.mean() / excess.std() * np.sqrt(DAYS),
        "cvar95_pct": -ordered[: int(0.05 * len(r))].mean() * 100,
        "cvar99_pct": -ordered[: int(0.01 * len(r))].mean() * 100,
        "max_drawdown_pct": (value / peak - 1).min() * 100,
        "t_m": t_m(r),
    }
