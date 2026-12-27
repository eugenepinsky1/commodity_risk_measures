# Why the Risk Measure Hardly Matters

Code for the working paper *Why the Risk Measure Hardly Matters: Volatility, MAD, and L-Moments in Commodity Futures Portfolios* by Eugene Pinsky.

We build long-only portfolios that differ only in how risk is measured, and compare them out of sample across estimation windows and rebalancing schedules.

| Name in code | Measure |
|---|---|
| `vol` | Standard deviation |
| `mad` | H, mean absolute deviation about the **median** |
| `mad_tail` | H(1 + T_M), where T_M is the MAD-based kurtosis |
| `lscale` | Second L-moment (half of Gini's mean difference) |
| `lscale_tail` | Second L-moment plus the largest multiple of the fourth that stays convex |
| `cvar` | Mean minus the average of the worst 5% of returns |

All six are convex in the portfolio weights, so each portfolio is solved to a relative tolerance of 1e-6.

## Run it

```
pip install -r requirements.txt
pytest                                        # no data needed
python scripts/simulate_tails.py              # no data needed
python scripts/run_backtests.py futures       # also: commodity_etfs, sectors, futures_cap15, futures_nocap
python scripts/reality_check.py futures
python scripts/quantile_ranges.py              # interquartile, 90% and 95% ranges (futures)
python scripts/make_paper_outputs.py           # tables and figures, written to paper/
```

The backtests need price files that are not included. See [data/README.md](data/README.md).

## Design

- **Windows:** 21, 63, 126 and 252 days, chosen separately from the rebalancing schedule (1, 3, 6 or 12 months).
- **No look-ahead:** weights use only returns before the rebalancing date.
- **Start months:** results for a schedule average over all possible starting months.
- **Holdings** drift between rebalancing dates, and costs apply to actual turnover.
- **Portfolios:** `min_risk` (fully invested), and `budget_normal` / `budget_empirical` (highest mean return at 10% annual risk, the rest in cash). The two budget versions convert the risk limit between measures with normal-distribution constants or with ratios observed in past data.

| Panel | Period | Weight cap | Cost per unit traded | Cash return |
|---|---|---|---|---|
| `futures`: 15 Bloomberg total-return sub-indices | Jan 2008 to Sep 2026 | 20% | 5 bps | 3-month T-bill |
| `commodity_etfs`: GLD, SLV, PPLT, USO, UNG, DBA | Feb 2011 to Aug 2026 | 35% | 5 bps | 13-week T-bill |
| `sectors`: nine Select Sector SPDR ETFs | Jan 2000 to Dec 2025 | 25% | 2 bps | zero |

## Files

```
src/risk_measures.py       measures and solver
src/quantile_ranges.py     local search for minimum quantile ranges
src/backtest.py            weights, holdings, costs, performance
src/datasets.py            the three panels
scripts/run_backtests.py   results/<panel>_performance.csv and _weight_distance.csv
scripts/reality_check.py   White's Reality Check against the volatility portfolio
scripts/quantile_ranges.py results/futures_quantile_ranges.csv, against the volatility portfolio
scripts/make_paper_outputs.py  LaTeX tables and PDF figures
scripts/simulate_tails.py  how different tails must be before the measure matters
tests/                     definitions, convexity, and solver checks
results/                   output of the scripts
```

`final_value` is the value of 100 invested at the start. `distance_to_vol` is half the sum of absolute weight differences, averaged over months.

## Known limits

- Quantile ranges are not convex, so those portfolios are local optima, the best found from six starting points.
- One of the 16,200 futures optimizations stops at the iteration limit slightly above the tolerance.
- The copper ETF (CPER) is excluded because the source file has an apparent bad price in December 2014.

## License

The code is released under the MIT License. The data are not covered by it.
