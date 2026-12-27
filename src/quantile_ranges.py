"""Minimum-risk portfolios when risk is a quantile range, such as the interquartile range.

The range is the distance between two ordered returns: with n returns and tail share p, the
floor(p n) lowest and the floor(p n) highest are left out. Quantile ranges are not convex in
the weights, so `minimize_range` searches for a local optimum. Given a portfolio, it fixes which
days lie outside the range and solves a linear program that makes the interval holding all other
days as narrow as possible. Each step can only reduce the range. The search is run from several
starting portfolios, and the best result is kept.
"""
import highspy
import numpy as np

RANGES = {"iqr": 0.25, "range90": 0.05, "range95": 0.025}  # tail share left out on each side


def width(x, p):
    s = np.sort(x)
    k = int(p * len(x))
    return s[-1 - k] - s[k]


def _step(returns, p, w, cap):
    n, m = returns.shape
    k = int(p * n)
    inside = 100 * returns[np.argsort(returns @ w, kind="stable")[k:n - k]]
    q, inf = len(inside), highspy.kHighsInf
    # variables: weights, lower end, upper end
    a = np.zeros((2 * q + 1, m + 2))
    a[:q, :m], a[:q, m] = inside, -1
    a[q:2 * q, :m], a[q:2 * q, m + 1] = inside, -1
    a[2 * q, :m] = 1
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = m + 2, 2 * q + 1
    lp.col_cost_ = np.r_[np.zeros(m), -1.0, 1.0]
    lp.col_lower_ = np.r_[np.zeros(m), -inf, -inf]
    lp.col_upper_ = np.r_[np.full(m, cap), inf, inf]
    lp.row_lower_ = np.r_[np.zeros(q), np.full(q, -inf), 1]
    lp.row_upper_ = np.r_[np.full(q, inf), np.zeros(q), 1]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.arange(0, a.size + 1, m + 2)
    lp.a_matrix_.index_ = np.tile(np.arange(m + 2), len(a))
    lp.a_matrix_.value_ = a.ravel()
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    solver.passModel(lp)
    solver.run()
    assert solver.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return np.clip(np.array(solver.getSolution().col_value)[:m], 0, cap)


def minimize_range(returns, p, cap, starts):
    """Best local optimum over the starting portfolios, and the range reached from each."""
    best, values = None, []
    for w in starts:
        value = width(returns @ w, p)
        for _ in range(50):
            new = _step(returns, p, w, cap)
            new_value = width(returns @ new, p)
            if new_value >= value * (1 - 1e-7):
                break
            w, value = new, new_value
        if best is None or value < min(values):
            best = w
        values.append(value)
    return best, values
