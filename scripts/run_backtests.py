"""Backtests all measures on one panel: python scripts/run_backtests.py futures|commodity_etfs|sectors

Writes results/<panel>_performance.csv and results/<panel>_weight_distance.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from backtest import DESIGNS, first_starts, performance, staggered, target_weights  # noqa: E402
from datasets import PANELS  # noqa: E402
from risk_measures import MEASURES  # noqa: E402

WINDOWS = [21, 63, 126, 252]
SCHEDULES = [1, 3, 6, 12]


def weights_job(args):
    name, measure, window = args
    p = PANELS[name]()
    return args[1:], target_weights(measure, p.returns.to_numpy(), p.cash, p.returns.index,
                                    window, p.start, p.cap)


def compute_weights(name, processes=2):
    jobs = [(name, m, w) for w in WINDOWS for m in MEASURES]
    with Pool(processes) as pool:
        out = dict(pool.map(weights_job, jobs, chunksize=1))
    print("problems that did not converge:", sum(f for _, f in out.values()))
    return {k: w for k, (w, _) in out.items()}


def main(name):
    p = PANELS[name]()
    r, cash = p.returns.to_numpy(), p.cash
    starts = first_starts(p.returns.index, p.start)
    first = starts[0]
    weights = compute_weights(name)
    rows = []

    def add(portfolio, design, window, every, x, turnover, in_cash):
        rows.append(dict(portfolio=portfolio, design=design, window=window, rebalance_months=every,
                         **performance(x, cash[first:]), turnover_per_year=turnover, cash_share=in_cash))

    for b in p.benchmarks:
        add(b, "benchmark", "", "", p.benchmarks[b].to_numpy()[first:], 0, 0)
    equal = np.full((len(starts), r.shape[1]), 1 / r.shape[1])
    for f in SCHEDULES:
        x, t = staggered(equal, r, cash, starts, f, p.cost)
        add("equal_weight", "benchmark", "", f, x, t, 0)
    for d, design in enumerate(DESIGNS):
        for window in WINDOWS:
            for m in MEASURES:
                w = weights[m, window][d]
                for f in SCHEDULES:
                    x, t = staggered(w, r, cash, starts, f, p.cost)
                    add(m, design, window, f, x, t, (1 - w.sum(1)).mean())
    out = ROOT / "results"
    pd.DataFrame(rows).round(6).to_csv(out / f"{name}_performance.csv", index=False)

    dist = [dict(design=design, window=window, measure=m,
                 distance_to_vol=(np.abs(weights[m, window][d] - weights["vol", window][d]).sum(1) / 2).mean())
            for d, design in enumerate(DESIGNS) for window in WINDOWS for m in MEASURES[1:]]
    pd.DataFrame(dist).round(6).to_csv(out / f"{name}_weight_distance.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
