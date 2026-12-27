"""Loads the four return panels. See data/README.md for how to obtain the files."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Panel:
    returns: pd.DataFrame   # daily simple returns of the assets
    cash: np.ndarray        # daily return on cash
    benchmarks: pd.DataFrame
    cap: float              # largest weight per asset
    cost: float             # per unit of turnover
    start: str              # first day of the backtest is the first month start on or after this


def futures(cap=0.20):
    tr = pd.read_csv(DATA / "TR_indices_top15_2006-2026.csv", index_col="Date", parse_dates=True)
    bcom = pd.read_csv(DATA / "BCOMTR_2006-2026.csv", index_col="Date", parse_dates=True)["BCOMTR"]
    r = tr.pct_change().assign(BCOM=bcom.pct_change()).loc["2006-12-01":]
    rate = pd.read_csv(DATA / "tb3ms.csv").set_index("date")["rate"]
    cash = r.index.strftime("%Y-%m").map(rate).to_numpy(dtype=float) / 100 / 252
    return Panel(r[tr.columns], cash, r[["BCOM"]], cap, 5e-4, "2008-01-01")


def _etf(assets, cap):
    p = pd.read_csv(DATA / "daily_adjclose_wide.csv", index_col="Date", parse_dates=True)
    cash = p["^IRX"].ffill().shift(1).clip(lower=0) / 100 / 252
    p = p[list(dict.fromkeys(assets + ["DBC", "SPY"]))].dropna()
    r = p.pct_change().dropna()
    start = str(r.index[252].date())  # one year of returns before the first estimate
    return Panel(r[assets], cash.reindex(r.index).to_numpy(), r[["DBC", "SPY"]], cap, 5e-4, start)


def commodity_etfs():
    return _etf(["GLD", "SLV", "PPLT", "USO", "UNG", "DBA"], 0.35)


def sectors():
    p = pd.read_csv(DATA / "sector_returns.csv", index_col="Date", parse_dates=True)
    names = ["XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLK", "XLU"]
    return Panel(p[names], np.zeros(len(p)), p[["^GSPC"]], 0.25, 2e-4, "2000-01-01")


PANELS = {"futures": futures, "futures_cap15": partial(futures, 0.15), "futures_nocap": partial(futures, 1.0),
          "commodity_etfs": commodity_etfs, "sectors": sectors}
