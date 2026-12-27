"""How different must tails be before the risk measure matters? Needs no data.

15 assets, Gaussian copula with correlation 0.25, equal volatility. Seven have Student t returns,
eight are normal. Writes results/simulation_population.csv (almost no estimation error) and
results/simulation_estimation_error.csv (126-day samples).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from risk_measures import MEASURES, optimize, t_m  # noqa: E402

N_ASSETS, N_HEAVY, RHO, DRAWS = 15, 7, 0.25, 120_000


def simulate(rng):
    chol = np.linalg.cholesky((1 - RHO) * np.eye(N_ASSETS) + RHO)
    z = rng.normal(size=(DRAWS, N_ASSETS)) @ chol.T
    return z, norm.cdf(z[:, :N_HEAVY])


def with_tails(z, u, nu):
    x = z.copy()
    if nu:
        x[:, :N_HEAVY] = t.ppf(u, nu) * np.sqrt((nu - 2) / nu)
    return x / 100


def tail_loss(x, p=0.01):
    k = int(p * len(x))
    return -np.partition(x, k)[:k].mean()


def distance(a, b):
    return np.abs(a - b).sum() / 2


def main():
    rng = np.random.default_rng(1)
    train, test = simulate(rng), simulate(rng)
    rows = []
    for nu in (0, 10, 6, 4, 3):
        x, y = with_tails(*train, nu), with_tails(*test, nu)
        w = {m: optimize(m, x)[0] for m in MEASURES}
        base = tail_loss(y @ w["vol"])
        for m in MEASURES:
            rows.append(dict(degrees_of_freedom=nu or "normal", measure=m, t_m_heavy=t_m(x[:, 0]), t_m_normal=t_m(x[:, -1]),
                             share_heavy=w[m][:N_HEAVY].sum(), distance_to_vol=distance(w[m], w["vol"]),
                             cvar99_change_pct=(tail_loss(y @ w[m]) / base - 1) * 100))
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results/simulation_population.csv", index=False)

    x = with_tails(*train, 4)
    ideal = {m: optimize(m, x)[0] for m in MEASURES}
    own, to_vol = {m: [] for m in MEASURES}, {m: [] for m in MEASURES}
    for i in range(200):
        s = x[i * 126:(i + 1) * 126]
        w = {m: optimize(m, s)[0] for m in MEASURES}
        for m in MEASURES:
            own[m].append(distance(w[m], ideal[m]))
            to_vol[m].append(distance(w[m], w["vol"]))
    pd.DataFrame([dict(measure=m, distance_to_own_ideal=np.mean(own[m]), distance_to_vol_same_sample=np.mean(to_vol[m]),
                       ideal_distance_to_vol=distance(ideal[m], ideal["vol"])) for m in MEASURES]
                 ).round(4).to_csv(ROOT / "results/simulation_estimation_error.csv", index=False)


if __name__ == "__main__":
    main()
