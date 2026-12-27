"""Tables (LaTeX) and figures (PDF) for the paper. Run after the other scripts.

python scripts/make_paper_outputs.py   ->  paper/tables/*.tex, paper/figures/*.pdf, paper/numbers.txt
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reality_check import bootstrap_counts
from run_backtests import MEASURES, PANELS, ROOT, SCHEDULES, WINDOWS, compute_weights, first_starts, staggered
from risk_measures import a_m, risk, t_m

OUT = ROOT / "paper"
NAME = {"vol": "Volatility", "mad": r"$H$", "mad_tail": r"$H(1+T_M)$", "lscale": r"$\lambda_2$",
        "lscale_tail": r"$\lambda_2+\theta\lambda_4$", "cvar": "CVaR", "equal_weight": "Equal weight", "BCOM": "BCOM"}
COLOR = {"vol": "#1a1a1a", "mad": "#0072B2", "mad_tail": "#56B4E9", "lscale": "#D55E00", "lscale_tail": "#E69F00", "cvar": "#6B6B6B"}
STYLE = {"vol": ("o", "-"), "mad": ("s", "-"), "mad_tail": ("s", "--"), "lscale": ("^", "-"), "lscale_tail": ("^", "--"), "cvar": ("D", ":")}
notes = []


def note(*a):
    line = " ".join(str(x) for x in a)
    notes.append(line)
    print(line)


def num(x, d):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", "$-$")


def table(name, rows):
    (OUT / "tables" / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" if isinstance(r, list) else r for r in rows) + "\n")


def commodities():
    p = PANELS["futures"]()
    q = p.returns.loc["2008-01-01":]
    rows, stats = [], []
    for c in q:
        x = q[c].to_numpy()
        s = dict(vol=x.std(ddof=1) * 252**.5 * 100, H=risk("mad", x) * 252**.5 * 100, a=a_m(x), t=t_m(x),
                 l=l_kurtosis(x), k=kurtosis(x), lo=x.min() * 100, hi=x.max() * 100)
        stats.append(s)
        rows.append([c, num(s["vol"], 1), num(s["H"], 1), num(s["a"], 3), num(s["t"], 3), num(s["l"], 3), num(s["k"], 1), num(s["lo"], 1), num(s["hi"], 1)])
    table("commodities", rows)
    s = pd.DataFrame(stats, index=q.columns)
    cv = lambda v: v.std(ddof=0) / v.mean()
    note("days", len(q), "coefficient of variation: H", round(cv(s.H), 4), " 1+T_M", round(cv(1 + s.t), 4), " 1+theta*tau4", round(cv(1 + 2 / 3 * s.l), 4))
    note("range 1+T_M", (1 + s.t).min().round(3), (1 + s.t).max().round(3), "range H", s.H.min().round(1), s.H.max().round(1),
         "mean correlation", round(q.corr().to_numpy()[np.triu_indices(15, 1)].mean(), 3))
    fig, ax = plt.subplots(figsize=(5.3, 3.5), layout="constrained")
    o = s.sort_values("H")
    y = np.arange(len(o))
    ax.axvline(1, color="#bbbbbb", lw=0.8, zorder=0)
    ax.scatter(o.H / o.H.mean(), y, color=COLOR["mad"], marker="s", s=22, label="Scale: $H$", zorder=3)
    ax.scatter((1 + o.t) / (1 + o.t).mean(), y, facecolor="white", edgecolor=COLOR["lscale"], marker="o", s=26, lw=1.2, label="Tail shape: $1+T_M$", zorder=3)
    ax.set_yticks(y, o.index)
    ax.set_xlim(0.45, 1.8)
    ax.set_xlabel("Value relative to the average of the 15 commodities")
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=2)
    return fig, "scale_vs_shape"


def l_kurtosis(x):
    x = np.sort(x)
    n, i = len(x), np.arange(len(x), dtype=float)
    b0, b1 = x.mean(), (x * i).sum() / (n * (n - 1))
    b2 = (x * i * (i - 1)).sum() / (n * (n - 1.0) * (n - 2))
    b3 = (x * i * (i - 1) * (i - 2)).sum() / (n * (n - 1.0) * (n - 2) * (n - 3))
    return (20 * b3 - 30 * b2 + 12 * b1 - b0) / (2 * b1 - b0)


def performance_table():
    f = pd.read_csv(ROOT / "results/futures_performance.csv")
    cols = [("final_value", 0), ("vol_pct", 1), ("sharpe", 2), ("cvar95_pct", 2), ("cvar99_pct", 2), ("max_drawdown_pct", 1), ("turnover_per_year", 2)]
    rows = []
    for design, label in (("min_risk", "Minimum risk"), ("budget_empirical", r"Risk budget, 10\%")):
        for w in (126, 252):
            rows.append(r"\midrule" + "\n" + rf"\multicolumn{{8}}{{l}}{{\textit{{{label}, {w}-day window}}}} \\")
            for m in MEASURES:
                r = f[(f.design == design) & (f.window == w) & (f.portfolio == m) & (f.rebalance_months == 3)].iloc[0]
                rows.append([NAME[m]] + [num(r[c], d) for c, d in cols])
    rows.append(r"\midrule" + "\n" + r"\multicolumn{8}{l}{\textit{Benchmarks}} \\")
    for b in ("equal_weight", "BCOM"):
        r = f[(f.portfolio == b) & ((f.rebalance_months == 3) | (b == "BCOM"))].iloc[0]
        rows.append([NAME[b]] + [num(r[c], d) for c, d in cols])
    table("performance", rows)
    g = f[f.design != "benchmark"]
    for design in ("min_risk", "budget_empirical"):
        z = g[g.design == design]
        for lab, zz in (("all six", z), ("without CVaR", z[z.portfolio != "cvar"])):
            rng = lambda keys: zz.groupby(keys).sharpe.agg(np.ptp).mean()
            note("average Sharpe range,", design, lab, "| across measures", round(rng(["window", "rebalance_months"]), 3),
                 "| windows", round(rng(["portfolio", "rebalance_months"]), 3), "| schedules", round(rng(["portfolio", "window"]), 3))
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.9), sharey=True, layout="constrained")
    for ax, (design, title) in zip(axes, (("min_risk", "Minimum risk"), ("budget_empirical", "Risk budget, 10%"))):
        for m in MEASURES:
            s = g[(g.design == design) & (g.portfolio == m)].groupby("window").sharpe.mean()
            mk, ls = STYLE[m]
            ax.plot(range(4), s.loc[WINDOWS], color=COLOR[m], marker=mk, ls=ls, ms=4, lw=1.2, label=NAME[m], markerfacecolor="white" if ls == "--" else COLOR[m])
        ax.axhline(f[f.portfolio == "equal_weight"].sharpe.mean(), color="#999999", lw=0.8, ls=(0, (6, 3)), label="Equal weight", zorder=0)
        ax.set_xticks(range(4), WINDOWS)
        ax.set_title(title)
        ax.margins(0.08)
        ax.set_xlabel("Estimation window (days)")
    axes[0].set_ylabel("Sharpe ratio")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=4)
    return fig, "sharpe_by_window"


def bootstrap_tables(draws=5000):
    p = PANELS["futures"]()
    r, cash = p.returns.to_numpy(), p.cash
    starts = first_starts(p.returns.index, p.start)
    c = cash[starts[0]:]
    n = len(c)
    weights = compute_weights("futures")
    counts = bootstrap_counts(n, draws, 21, 7)

    def stats(x):
        def moments(y):
            m = np.r_[y.mean(), counts @ y / n]
            v = np.r_[y.var(), counts @ (y * y) / n - (counts @ y / n) ** 2]
            return m, np.sqrt(v)
        m, s = moments(x - c)
        _, sx = moments(x)
        order = np.argsort(x)
        k = int(0.05 * n)
        cum = np.cumsum(counts[:, order], 1)
        take = np.diff(np.minimum(cum, k), axis=1, prepend=0)  # the k worst days of each draw
        tail = -np.r_[x[order][:k].mean(), take @ x[order] / k]
        return np.array([m / s * 252**.5, sx * 252**.5 * 100, tail * 100])

    rows = []
    for d, label in ((2, "Minimum risk"), (1, r"Risk budget, 10\%")):
        for w in (126, 252):
            rows.append(r"\midrule" + "\n" + rf"\multicolumn{{4}}{{l}}{{\textit{{{label}, {w}-day window}}}} \\")
            s = {m: stats(staggered(weights[m, w][d], r, cash, starts, 3, p.cost)[0]) for m in MEASURES}
            for m in MEASURES[1:]:
                diff = s[m] - s["vol"]
                lo, hi = np.percentile(diff[:, 1:], [2.5, 97.5], axis=1)
                rows.append([NAME[m]] + [f"{num(diff[j, 0], 3)} [{num(lo[j], 3)}, {num(hi[j], 3)}]" for j in range(3)])
            ew = stats(staggered(np.full((len(starts), 15), 1 / 15), r, cash, starts, 3, p.cost)[0])
            diff = s["vol"] - ew
            lo, hi = np.percentile(diff[:, 1:], [2.5, 97.5], axis=1)
            note("volatility minus equal weight", label, w, [f"{diff[j, 0]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]" for j in range(3)])
    table("differences", rows)
    x = {k: staggered(weights[k[1], k[2]][k[0]], r, cash, starts, k[3], p.cost)[0] - c for k in
         [(d, m, w, f) for d in (1, 2) for m in MEASURES for w in WINDOWS for f in SCHEDULES]}
    sh = lambda y: y.mean() / y.std() * 252**.5
    for lab, sl in (("first half", slice(0, n // 2)), ("second half", slice(n // 2, n))):
        note(lab, "average Sharpe difference from volatility", {m: round(np.mean([sh(x[d, m, w, f][sl]) - sh(x[d, "vol", w, f][sl])
             for d in (1, 2) for w in WINDOWS for f in SCHEDULES]), 4) for m in MEASURES[1:]})


def other_tables():
    rc = pd.read_csv(ROOT / "results/futures_reality_check.csv")
    label = {"L-moments": r"L-moments ($\lambda_2$, $\lambda_2+\theta\lambda_4$)", "MAD": r"MAD ($H$, $H(1+T_M)$)", "all": "All five measures"}
    table("reality_check", [[label[r.group], str(r.configurations), num(r.mean_difference, 4), f"[{num(r.ci_low, 3)}, {num(r.ci_high, 3)}]",
                             num(r.smallest, 3), num(r.largest, 3), num(r.p_reality_check, 2)] for r in rc.itertuples()])
    rows = []
    for name, lab in (("futures", "15 futures"), ("commodity_etfs", "6 commodity ETFs"), ("sectors", "9 sector ETFs")):
        f = pd.read_csv(ROOT / f"results/{name}_performance.csv")
        f = f[f.design.isin(["min_risk", "budget_empirical"])]
        k = ["design", "window", "rebalance_months"]
        s = f.pivot_table(index=k, columns="portfolio", values="sharpe")
        w = pd.read_csv(ROOT / f"results/{name}_weight_distance.csv")
        w = w[(w.design == "min_risk") & w.window.isin([126, 252])].groupby("measure").distance_to_vol.mean()
        rows.append([lab, "Sharpe difference"] + [num((s[m] - s.vol).mean(), 3) for m in MEASURES[1:]])
        rows.append(["", r"Weight distance (\%)"] + [num(w[m] * 100, 1) for m in MEASURES[1:]])
    table("panels", rows)
    s = pd.read_csv(ROOT / "results/simulation_population.csv")
    e = pd.read_csv(ROOT / "results/simulation_estimation_error.csv").set_index("measure")
    z = s[s.degrees_of_freedom == "4"].set_index("measure")
    table("simulation", [[NAME[m], num(z.share_heavy[m] * 100, 0), num(z.cvar99_change_pct[m], 1), num(e.ideal_distance_to_vol[m] * 100, 1),
                          num(e.distance_to_own_ideal[m] * 100, 1)] for m in MEASURES])
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.9), layout="constrained")
    order = ["normal", "10", "6", "4", "3"]
    for m in MEASURES:
        v = s[s.measure == m].set_index("degrees_of_freedom").loc[order]
        mk, ls = STYLE[m]
        for ax, y in zip(axes, (v.share_heavy * 100, v.cvar99_change_pct)):
            ax.plot(range(5), y, color=COLOR[m], marker=mk, ls=ls, ms=4, lw=1.2, label=NAME[m], markerfacecolor="white" if ls == "--" else COLOR[m])
    for ax in axes:
        ax.set_xticks(range(5), ["Normal", "10", "6", "4", "3"])
        ax.set_xlabel("Degrees of freedom of the\nheavy-tailed assets")
        ax.margins(0.08)
    axes[0].set_ylabel("Weight in heavy-tailed assets (%)")
    axes[1].set_ylabel("Change in 99% CVaR relative\nto the volatility portfolio (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=3)
    return fig, "simulation"


def quantile_table():
    q = pd.read_csv(ROOT / "results/futures_quantile_ranges.csv").set_index("measure")
    columns = ["mad", "lscale", "iqr", "range90", "range95"]
    rows = []
    for label, c, d in ((r"Volatility (\%)", "volatility_pct", 1), (r"Worst-1\% loss (\%)", "worst_loss_pct", 1), ("Sharpe ratio", "sharpe", 3)):
        rows += [[label] + [num(q.loc[m, c], d) for m in columns],
                 [""] + [f"[{num(q.loc[m, c + '_low'], d)}, {num(q.loc[m, c + '_high'], d)}]" for m in columns]]
    rows += [r"\midrule", ["Turnover per year"] + [num(q.loc[m, "turnover"], 2) for m in columns]]
    table("quantile", rows)


def main(style=None, check=None):
    if style:
        style()
    else:
        plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                             "ytick.labelsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight"})
    for d in ("tables", "figures"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for make in (commodities, performance_table, other_tables):
        fig, name = make()
        path = OUT / "figures" / f"{name}.pdf"
        fig.savefig(path, metadata={"CreationDate": None})
        if check:
            check(fig, str(path))
        plt.close(fig)
    bootstrap_tables()
    quantile_table()
    (OUT / "numbers.txt").write_text("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
