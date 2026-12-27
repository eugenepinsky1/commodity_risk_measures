"""Is any measure better than volatility? White's Reality Check over all configurations.

python scripts/reality_check.py futures

Each configuration (design, window, schedule) compares the Sharpe ratio of a measure with that of
the volatility portfolio in the same configuration. Stationary bootstrap, mean block 21 days.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_backtests import PANELS, ROOT, SCHEDULES, WINDOWS, MEASURES, compute_weights, first_starts, staggered

GROUPS = {"L-moments": ["lscale", "lscale_tail"], "median MAD": ["mad", "mad_tail"], "all": MEASURES[1:]}


def bootstrap_counts(n, draws, mean_block, seed):
    """How often each day appears in each stationary-bootstrap sample."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, n), np.float32)
    for b in range(draws):
        new = rng.random(n) < 1 / mean_block
        new[0] = True
        first = rng.integers(0, n, n)
        block = np.cumsum(new) - 1
        pos = np.flatnonzero(new)
        counts[b] = np.bincount((first[pos][block] + np.arange(n) - pos[block]) % n, minlength=n)
    return counts


def main(name, draws=3000):
    p = PANELS[name]()
    r, cash = p.returns.to_numpy(), p.cash
    starts = first_starts(p.returns.index, p.start)
    weights = compute_weights(name)
    n = len(r) - starts[0]
    counts = bootstrap_counts(n, draws, 21, 11)

    def sharpe(x):  # first entry: the sample; the rest: bootstrap draws
        m = counts @ x / n
        v = counts @ (x * x) / n - m * m
        return np.r_[x.mean() / x.std(), m / np.sqrt(v)] * np.sqrt(252)

    s = {(d, w, m, f): sharpe(staggered(weights[m, w][d], r, cash, starts, f, p.cost)[0] - cash[starts[0]:])
         for d in (1, 2) for w in WINDOWS for m in MEASURES for f in SCHEDULES}
    rows = []
    for group, ms in GROUPS.items():
        diff = np.array([s[d, w, m, f] - s[d, w, "vol", f]
                         for d in (1, 2) for w in WINDOWS for f in SCHEDULES for m in ms])
        obs, centered = diff[:, 0], diff[:, 1:] - diff[:, :1]
        se = centered.std(1)
        lo, hi = np.percentile(diff[:, 1:].mean(0), [2.5, 97.5])
        rows.append(dict(group=group, configurations=len(obs), mean_difference=obs.mean(), ci_low=lo, ci_high=hi,
                         largest=obs.max(), smallest=obs.min(),
                         p_reality_check=((centered / se[:, None]).max(0) >= (obs / se).max()).mean()))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / "results" / f"{name}_reality_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
