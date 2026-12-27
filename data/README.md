# Data

Nothing in this folder is tracked by Git except this file. The price data are licensed or belong to third parties, so please do not commit them. Put these files here:

| File | Contents | Source |
|---|---|---|
| `TR_indices_top15_2006-2026.csv` | `Date`, then daily levels of 15 single-commodity total-return sub-indices: WTI crude oil, Brent crude oil, gold, natural gas, soybeans, silver, aluminium, corn, copper, nickel, soybean oil, live cattle, zinc, Chicago wheat, coffee | Bloomberg, field `PX_LAST` (for example `BCOMCLTR Index` for WTI). Subscription required |
| `BCOMTR_2006-2026.csv` | `Date`, `BCOMTR` | Bloomberg, `BCOMTR Index`, field `PX_LAST`. Subscription required |
| `tb3ms.csv` | `date` (YYYY-MM), `rate` (percent) | FRED series [TB3MS](https://fred.stlouisfed.org/series/TB3MS) |
| `daily_adjclose_wide.csv` | `Date`, then adjusted closes, including GLD, SLV, PPLT, USO, UNG, DBA, DBC, SPY and the 13-week T-bill rate `^IRX` | [manisahni/marketdata](https://github.com/manisahni/marketdata), taken from Yahoo Finance; version used here ends 20 August 2026 |
| `sector_returns.csv` | `Date`, then daily returns of nine sector ETFs and `^GSPC` | `Data/combined.csv` in [SidShah2953/MAD-and-Quantile-Portfolios](https://github.com/SidShah2953/MAD-and-Quantile-Portfolios), renamed |

The simulation and the tests need no data.
