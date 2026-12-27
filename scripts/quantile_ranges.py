"""Minimum-range portfolios of commodity futures, compared with the minimum-volatility portfolio.

python scripts/quantile_ranges.py   ->  results/futures_quantile_ranges.csv   (about 3 minutes on two cores)

Windows of 63, 126 and 252 days (a window of 21 days leaves no return outside the 95% range) and
four rebalancing schedules, 12 configurations in all.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from reality_check import bootstrap_counts
from run_backtests import MEASURES, PANELS, ROOT, SCHEDULES, first_starts, staggered  # also sets the import path
from quantile_ranges import RANGES, minimize_range
from risk_measures import optimize

LONG_WINDOWS = [63, 126, 252]


def job(window):
    """Weights at every month start for the six convex measures and the three ranges."""
    p = PANELS["futures"]()
    r = p.returns.to_numpy()
    starts = first_starts(p.returns.index, p.start)
    weights = {n: np.zeros((len(starts), r.shape[1])) for n in MEASURES + list(RANGES)}
    spread = {n: [] for n in RANGES}
    for k, i in enumerate(starts):
        x = r[i - window:i] - p.cash[i - window:i, None]
        for m in MEASURES:
            weights[m][k] = optimize(m, x, None, p.cap)[0]
        for n, tail in RANGES.items():
            weights[n][k], values = minimize_range(x, tail, p.cap, [weights[m][k] for m in MEASURES])
            spread[n].append(max(values) / min(values) - 1)
    return weights, {n: np.mean(v) for n, v in spread.items()}


def main(draws=3000):
    p = PANELS["futures"]()
    r, cash = p.returns.to_numpy(), p.cash
    starts = first_starts(p.returns.index, p.start)
    with Pool(2) as pool:
        solved = dict(zip(LONG_WINDOWS, pool.map(job, LONG_WINDOWS, chunksize=1)))
    n = len(r) - starts[0]
    counts = bootstrap_counts(n, draws, 21, 11)
    excess_cash = cash[starts[0]:]
    k = int(0.01 * n)

    def statistics(x):
        """Volatility, average loss on the worst 1% of days, Sharpe ratio: the sample, then bootstrap draws."""
        c = np.vstack([np.ones(n, np.float32), counts])
        mean = c @ x / n
        vol = np.sqrt(c @ (x * x) / n - mean**2)
        order = np.argsort(x)
        before = np.cumsum(c[:, order], 1) - c[:, order]
        loss = -(np.clip(k - before, 0, c[:, order]) @ x[order]) / k
        e = x - excess_cash
        m = c @ e / n
        return np.stack([vol, loss, m / np.sqrt(c @ (e * e) / n - m * m) * 252**0.5])

    names = ["vol", "mad", "lscale"] + list(RANGES)
    stats, turnover = {}, {a: [] for a in names}
    for w in LONG_WINDOWS:
        for every in SCHEDULES:
            for a in names:
                x, t = staggered(solved[w][0][a], r, cash, starts, every, p.cost)
                stats[a, w, every] = statistics(x)
                turnover[a].append(t)
    configurations = [(w, every) for w in LONG_WINDOWS for every in SCHEDULES]
    rows = []
    for a in names[1:]:
        s, v = (np.stack([stats[b, w, e] for w, e in configurations]) for b in (a, "vol"))
        d = np.stack([100 * (s[:, 0] / v[:, 0] - 1), 100 * (s[:, 1] / v[:, 1] - 1), s[:, 2] - v[:, 2]], 1)
        row = {"measure": a, "configurations": len(configurations)}
        for q, label in enumerate(("volatility_pct", "worst_loss_pct", "sharpe")):
            low, high = np.percentile(d[:, q, 1:].mean(0), [2.5, 97.5])
            row.update({label: d[:, q, 0].mean(), f"{label}_low": low, f"{label}_high": high, f"{label}_positive": (d[:, q, 0] > 0).sum()})
        row.update(turnover=np.mean(turnover[a]), turnover_vol=np.mean(turnover["vol"]))
        if a in RANGES:
            row["range_gap_of_local_optima_pct"] = 100 * np.mean([solved[w][1][a] for w in LONG_WINDOWS])
        rows.append(row)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / "results" / "futures_quantile_ranges.csv", index=False)
    print(out.set_index("measure").T.to_string())


if __name__ == "__main__":
    main()
