import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from quantile_ranges import RANGES, minimize_range, width
from risk_measures import MEASURES, NORMAL_VALUE, a_m, optimize, order_weights, risk, risk_and_gradient, t_m


@pytest.fixture
def panel():
    rng = np.random.default_rng(3)
    chol = np.linalg.cholesky(0.7 * np.eye(8) + 0.3)
    return rng.standard_t(4, size=(126, 8)) @ chol.T * np.linspace(0.5, 2, 8) / 100


def test_mad_is_about_the_median():
    x = np.random.default_rng(0).standard_t(3, size=101)
    assert risk("mad", x) == pytest.approx(np.abs(x - np.median(x)).mean())


def test_t_m_definition_and_hogg_ratio():
    x = np.sort(np.random.default_rng(1).standard_t(3, size=400))
    lo, hi = x[:200], x[200:]
    h = np.abs(x - np.median(x)).mean()
    direct = (np.abs(lo - np.median(lo)).mean() + np.abs(hi - np.median(hi)).mean()) / 2 / h
    hogg = (x[-100:].mean() - x[:100].mean()) / (hi.mean() - lo.mean())
    assert t_m(x) == pytest.approx(direct)
    assert t_m(x) == pytest.approx(hogg - 1)


def test_a_m_is_bounded():
    x = np.random.default_rng(2).lognormal(sigma=2, size=500)
    assert 0 < a_m(x) <= 1


def test_lscale_is_half_gini_mean_difference():
    x = np.random.default_rng(4).normal(size=60)
    gini = np.abs(x[:, None] - x).sum() / (60 * 59)
    assert risk("lscale", x) == pytest.approx(gini / 2)


@pytest.mark.parametrize("measure", MEASURES)
def test_normal_constants(measure):
    x = np.random.default_rng(5).normal(size=400_000)
    assert risk(measure, x) == pytest.approx(NORMAL_VALUE[measure], rel=0.01)


@pytest.mark.parametrize("measure", MEASURES[1:])
@pytest.mark.parametrize("n", [21, 63, 126, 252])
def test_convexity_condition(measure, n):
    assert (np.diff(order_weights(measure, n)) >= -1e-14).all()


@pytest.mark.parametrize("measure", MEASURES)
def test_minimum_risk_matches_a_general_solver(measure, panel):
    w, ok = optimize(measure, panel, cap=0.4)
    assert ok and w.sum() == pytest.approx(1) and w.max() <= 0.4 + 1e-9
    f = lambda v: risk_and_gradient(measure, panel, v)
    rng = np.random.default_rng(6)
    best = min(
        (z.fun / 100 for z in (
            minimize(lambda v: f(v)[0] * 100, rng.dirichlet(np.ones(8)), jac=lambda v: f(v)[1] * 100,
                     bounds=[(0, 0.4)] * 8, constraints={"type": "eq", "fun": lambda v: v.sum() - 1})
            for _ in range(5)) if abs(z.x.sum() - 1) < 1e-6))
    assert f(w)[0] <= best * (1 + 1e-5)


@pytest.mark.parametrize("measure", MEASURES)
def test_budget_is_respected(measure, panel):
    budget = 0.004 * NORMAL_VALUE[measure]
    w, ok = optimize(measure, panel, budget, cap=0.4)
    assert ok and w.sum() <= 1 + 1e-9
    assert risk_and_gradient(measure, panel, w)[0] <= budget * (1 + 1e-5)


@pytest.mark.parametrize("tail", RANGES.values())
def test_range_never_exceeds_that_of_the_starting_portfolios(tail, panel):
    starts = [np.ones(8) / 8, optimize("vol", panel, cap=0.4)[0]]
    w, values = minimize_range(panel, tail, 0.4, starts)
    assert w.sum() == pytest.approx(1) and w.max() <= 0.4 + 1e-9
    assert width(panel @ w, tail) == pytest.approx(min(values))
    assert min(values) <= min(width(panel @ s, tail) for s in starts) * (1 + 1e-9)
