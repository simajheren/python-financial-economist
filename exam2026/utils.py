"""
Helper functions for the exam notebooks.

Notation as in the course: w portfolio weights, w_b benchmark weights, Σ covariance matrix, μ expected excess
returns, π = δΣw_b equilibrium-implied excess returns, δ risk aversion, ENC effective number of constituents.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

# Rows of summary_table that format_table shows as percentages
PCT_ROWS = ["Arithmetic mean (ann.)", "Geometric mean (ann.)", "Vol (ann.)", "Max drawdown", "CVaR 5% (monthly)",
            "Active return vs market-cap (ann.)", "Tracking error (ann.)", "Turnover (ann.)"]
# p-value rows of summary_table (format_table shows them to 3 decimals)
P_ROWS = ["p-value: Sharpe difference (Ledoit-Wolf HAC)", "p-value: active return (Newey-West)"]


def enc(weights, alpha=1):
    """
    Effective number of constituents ENC_α of portfolio weights (Hill number).

    ENC_1 = exp(-sum_i w_i ln w_i) (entropy), ENC_2 = 1 / sum_i w_i^2 (inverse HHI),
    other α: (sum_i w_i^α)^(1 / (1 - α)).

    Parameters
    ----------
    weights : pd.DataFrame, pd.Series or array
        Weights w summing to one; a DataFrame holds one portfolio per row. Missing weights are ignored.
    alpha : float, default 1
        Order α of the measure.

    Returns
    -------
    pd.Series (for a DataFrame) or float
    """
    w = np.nan_to_num(np.asarray(weights, dtype=float))

    if alpha == 1:
        # 0 * ln 0 = 0
        result = np.exp(-np.sum(w * np.log(np.where(w > 0, w, 1.0)), axis=-1))
    else:
        result = np.sum(np.where(w > 0, w, 0.0) ** alpha, axis=-1) ** (1.0 / (1.0 - alpha))

    if isinstance(weights, pd.DataFrame):
        return pd.Series(result, index=weights.index, name=f"ENC{alpha}")
    return float(result)


def ann_mean(returns, periods=12):
    """
    Annualised arithmetic mean return.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns.
    periods : int, default 12
        Periods per year (12 for monthly returns).

    Returns
    -------
    float or pd.Series
        Mean x periods.
    """
    return returns.mean() * periods


def ann_vol(returns, periods=12):
    """
    Annualised volatility.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns.
    periods : int, default 12
        Periods per year (12 for monthly returns).

    Returns
    -------
    float or pd.Series
        Standard deviation x sqrt(periods).
    """
    return returns.std() * np.sqrt(periods)


def sharpe(returns, rf, periods=12):
    """
    Annualised Sharpe ratio of returns in excess of the risk-free rate.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns.
    rf : pd.Series
        Risk-free rate per period, on the same index.
    periods : int, default 12
        Periods per year.

    Returns
    -------
    float or pd.Series
        Annualised mean / annualised volatility of the excess returns.
    """
    excess = returns.sub(rf, axis=0)
    return ann_mean(excess, periods) / ann_vol(excess, periods)


def max_drawdown(returns):
    """
    Maximum drawdown of the cumulative return index.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns; the index starts at 1 before the first return.

    Returns
    -------
    float or pd.Series
        Largest fall from a running peak (a negative number).
    """
    index = (1 + returns).cumprod()
    peak = index.cummax().clip(lower=1)  # the index starts at 1 before the first return
    return (index / peak - 1).min()


def var_hist(returns, level=0.05):
    """
    Historical Value-at-Risk, reported as a positive loss.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns.
    level : float, default 0.05
        Tail probability.

    Returns
    -------
    float or pd.Series
        Minus the `level` quantile of the returns.
    """
    return -returns.quantile(level)


def cvar_hist(returns, level=0.05):
    """
    Historical Conditional VaR (expected shortfall), reported as a positive loss.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic returns.
    level : float, default 0.05
        Tail probability.

    Returns
    -------
    float or pd.Series
        Minus the mean of the returns at or below the `level` quantile.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(cvar_hist, level=level)
    return -returns[returns <= returns.quantile(level)].mean()


def downside_deviation(returns, threshold=0.0):
    """
    Downside deviation of returns below a threshold, not annualised.

    Parameters
    ----------
    returns : array-like
        Periodic returns.
    threshold : float, default 0.0
        Target return per period.

    Returns
    -------
    float
        sqrt(mean(min(r - threshold, 0)^2)) over all periods.
    """
    return np.sqrt((np.minimum(np.asarray(returns, dtype=float) - threshold, 0) ** 2).mean())


def corr_ttest(x, y):
    """
    Pearson correlation with a two-sided t-test of zero correlation.

    t = r sqrt(n - 2) / sqrt(1 - r^2), n - 2 degrees of freedom; pairs with a missing value are dropped.
    Assumes independent observations (no overlap, no autocorrelation).

    Parameters
    ----------
    x, y : pd.Series
        The two series, aligned on their index.

    Returns
    -------
    pd.Series
        r, n, t, p-value.
    """
    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    r = xy.corr().iloc[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    return pd.Series({"r": r, "n": n, "t": t, "p-value": p})


def corr_ttest_bartlett(x, y):
    """
    Correlation t-test with Bartlett's effective sample size, for two autocorrelated series.

    n_eff = n (1 - ρ_x ρ_y) / (1 + ρ_x ρ_y), ρ = lag-1 autocorrelation (AR(1) approximation);
    then the t-test of corr_ttest with n_eff in place of n. Approximate.

    Parameters
    ----------
    x, y : pd.Series
        The two series, aligned on their index.

    Returns
    -------
    pd.Series
        n_eff, p-value (NaN if n_eff <= 2).
    """
    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    r = xy.corr().iloc[0, 1]
    rho = xy.iloc[:, 0].autocorr() * xy.iloc[:, 1].autocorr()
    n_eff = n * (1 - rho) / (1 + rho)
    if n_eff <= 2:
        return pd.Series({"n_eff": n_eff, "p-value": np.nan})
    t = r * np.sqrt((n_eff - 2) / (1 - r ** 2))
    return pd.Series({"n_eff": n_eff, "p-value": 2 * stats.t.sf(abs(t), n_eff - 2)})


def nw_lags(T):
    """
    Newey-West lag rule L = floor(4 (T / 100)^(2/9)), the default in hac_cov.

    Parameters
    ----------
    T : int
        Number of observations.

    Returns
    -------
    int
    """
    return int(4 * (T / 100) ** (2 / 9))


def hac_cov(x, lags=None):
    """
    Newey-West (Bartlett kernel) long-run covariance of the demeaned columns of x.

    Ψ = Γ_0 + sum_{j=1..L} (1 - j / (L + 1)) (Γ_j + Γ_j'), Γ_j = sum_t x_t x_{t-j}' / T.

    Parameters
    ----------
    x : array-like, T x k (or length T)
        Observations.
    lags : int, optional
        Number of lags L; default floor(4 (T / 100)^(2/9)).

    Returns
    -------
    np.ndarray
        k x k matrix Ψ.
    """
    x = np.asarray(x, dtype=float)
    x = (x - x.mean(axis=0)).reshape(len(x), -1)
    T = len(x)
    if lags is None:
        lags = nw_lags(T)
    psi = x.T @ x / T
    for j in range(1, lags + 1):
        gamma = x[j:].T @ x[:-j] / T
        psi += (1 - j / (lags + 1)) * (gamma + gamma.T)
    return psi


def mean_test_nw(x, lags=None, periods=12):
    """
    Newey-West t-test of H0: mean = 0 (e.g. mean active return).

    Parameters
    ----------
    x : array-like
        Periodic observations; missing values are dropped.
    lags : int, optional
        Newey-West lags (default as in hac_cov).
    periods : int, default 12
        Periods per year, for the annualised mean.

    Returns
    -------
    pd.Series
        mean (ann.), t, two-sided p-value (normal).
    """
    x = pd.Series(x).dropna()
    t = x.mean() / np.sqrt(hac_cov(x, lags)[0, 0] / len(x))
    return pd.Series({"mean (ann.)": x.mean() * periods, "t": t, "p-value": 2 * stats.norm.sf(abs(t))})


def sharpe_diff_test(r1, r2, rf, lags=None, periods=12):
    """
    Ledoit-Wolf (2008) test of H0: equal Sharpe ratios, on returns in excess of rf.

    Delta method on v = (μ_1, μ_2, g_1, g_2), g = E[r^2], SR_i = μ_i / sqrt(g_i - μ_i^2), with Ψ from
    hac_cov (Newey-West; Ledoit-Wolf use a prewhitened kernel instead).

    Parameters
    ----------
    r1, r2 : pd.Series
        Periodic returns of the two strategies.
    rf : pd.Series
        Risk-free rate per period.
    lags : int, optional
        Newey-West lags (default as in hac_cov).
    periods : int, default 12
        Periods per year.

    Returns
    -------
    pd.Series
        SR difference (ann.), t, two-sided p-value (normal).
    """
    x = pd.concat([r1, r2], axis=1).sub(rf, axis=0).dropna().to_numpy()
    mu, g = x.mean(axis=0), (x ** 2).mean(axis=0)
    var = g - mu ** 2
    diff = mu[0] / np.sqrt(var[0]) - mu[1] / np.sqrt(var[1])
    grad = np.array([g[0] / var[0] ** 1.5, -g[1] / var[1] ** 1.5,
                     -mu[0] / (2 * var[0] ** 1.5), mu[1] / (2 * var[1] ** 1.5)])
    psi = hac_cov(np.column_stack([x, x ** 2]), lags)
    t = diff / np.sqrt(grad @ psi @ grad / len(x))
    return pd.Series({"SR difference (ann.)": diff * np.sqrt(periods), "t": t, "p-value": 2 * stats.norm.sf(abs(t))})


def ewma_weights(n, half_life=104):
    """
    EWMA weights of a window of n observations, oldest first: 0.5^(age / half_life), age 0 for the newest observation,
    normalised to sum to one. The weights ewma_cov uses.

    Parameters
    ----------
    n : int
        Number of observations in the window.
    half_life : float, default 104
        Half-life in periods (np.inf gives equal weights 1 / n).

    Returns
    -------
    np.ndarray
        n weights, oldest first, summing to one.
    """
    w = 0.5 ** (np.arange(n)[::-1] / half_life)
    w /= w.sum()
    return w


def ewma_cov(returns, half_life=104, periods=52):
    """
    EWMA covariance matrix Σ of a window of returns, annualised.

    Weights 0.5^(age / half_life) (ewma_weights), newest observation weighted most, normalised to sum to one;
    returns are demeaned with the weighted mean.

    Parameters
    ----------
    returns : pd.DataFrame or array, T x N
        Window of returns, oldest first.
    half_life : float, default 104
        Half-life in periods (np.inf gives equal weights).
    periods : int, default 52
        Periods per year (52 for weekly returns).

    Returns
    -------
    pd.DataFrame (for a DataFrame) or np.ndarray
        N x N annualised covariance matrix.
    """
    x = np.asarray(returns, dtype=float)
    w = ewma_weights(len(x), half_life)
    dev = x - w @ x
    cov = (w[:, None] * dev).T @ dev * periods
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
    return cov


def risk_contributions(weights, cov):
    """
    Relative risk contributions (Euler decomposition of portfolio volatility).

    RC_i = w_i (Σw)_i / (w'Σw); the contributions sum to one.

    Parameters
    ----------
    weights : pd.Series or array
        Portfolio weights w.
    cov : pd.DataFrame or array
        Covariance matrix Σ.

    Returns
    -------
    pd.Series (for a Series) or np.ndarray
    """
    w, c = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    rc = w * (c @ w) / (w @ c @ w)
    if isinstance(weights, pd.Series):
        return pd.Series(rc, index=weights.index)
    return rc


def diversification_ratio(weights, cov):
    """
    Diversification ratio sum_i w_i σ_i / sqrt(w'Σw).

    Parameters
    ----------
    weights : pd.Series or array
        Portfolio weights w.
    cov : pd.DataFrame or array
        Covariance matrix Σ (σ_i = sqrt(Σ_ii)).

    Returns
    -------
    float
        1 for no diversification; higher means more.
    """
    w, c = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return (w @ np.sqrt(np.diag(c))) / np.sqrt(w @ c @ w)


def _as_weights(w, cov):
    """Return weights as a Series labelled like cov (if cov is a DataFrame), else an array."""
    if isinstance(cov, pd.DataFrame):
        return pd.Series(w, index=cov.columns)
    return w


def inverse_vol_weights(cov):
    """
    Inverse-volatility weights, w_i proportional to 1 / σ_i.

    Parameters
    ----------
    cov : pd.DataFrame or array
        Covariance matrix Σ.

    Returns
    -------
    pd.Series (labelled like cov) or np.ndarray
    """
    inv_vol = 1 / np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    return _as_weights(inv_vol / inv_vol.sum(), cov)


def erc_weights(cov):
    """
    Equal-risk-contribution (risk parity) weights, long-only and fully invested.

    Solves min 0.5 y'Σy - (1/N) sum_i ln y_i over y > 0 by cyclical coordinate descent (closed-form
    update of each y_i); w = y / sum(y) then has equal contributions w_i (Σw)_i.

    Parameters
    ----------
    cov : pd.DataFrame or array
        Covariance matrix Σ.

    Returns
    -------
    pd.Series (labelled like cov) or np.ndarray
    """
    c = np.asarray(cov, dtype=float)
    n = len(c)
    b = 1 / n
    y = np.ones(n) / np.sqrt(np.ones(n) @ c @ np.ones(n))
    for _ in range(10_000):
        y_old = y.copy()
        for i in range(n):
            # solve c_ii y_i^2 + a y_i - b = 0 for the positive root
            a = c[i] @ y - c[i, i] * y[i]
            y[i] = (-a + np.sqrt(a ** 2 + 4 * c[i, i] * b)) / (2 * c[i, i])
        if np.max(np.abs(y - y_old)) < 1e-12 * np.max(y):
            break
    else:
        raise RuntimeError("ERC optimisation did not converge")
    return _as_weights(y / y.sum(), cov)


def min_var_weights(cov):
    """
    Minimum-variance weights, long-only and fully invested: min w'Σw s.t. 1'w = 1, w >= 0 (scipy SLSQP).

    Parameters
    ----------
    cov : pd.DataFrame or array
        Covariance matrix Σ.

    Returns
    -------
    pd.Series (labelled like cov) or np.ndarray
    """
    c = np.asarray(cov, dtype=float)
    n = len(c)
    res = minimize(lambda w: w @ c @ w, np.ones(n) / n, jac=lambda w: 2 * c @ w, method="SLSQP",
                   bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-12, "maxiter": 1_000})
    if not res.success:
        raise RuntimeError(f"Min-var optimisation failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return _as_weights(w / w.sum(), cov)


def monthly_covs(weekly, months, window=260, half_life=104):
    """
    EWMA covariance Σ (ewma_cov, annualised) at each month-end, from the last `window` weekly returns up to it.

    Parameters
    ----------
    weekly : pd.DataFrame
        Weekly returns with a weekly PeriodIndex.
    months : iterable of pd.Period
        Month-ends (decision dates).
    window : int, default 260
        Number of weekly returns per estimate.
    half_life : float, default 104
        EWMA half-life in weeks (np.inf gives the equally weighted sample covariance).

    Returns
    -------
    dict
        {month: N x N covariance DataFrame}.
    """
    week_ends = weekly.index.end_time
    covs = {}
    for m in months:
        n = week_ends.searchsorted(m.end_time, side="right")
        if n < window:
            raise ValueError(f"{m}: only {n} weekly returns, need {window}")
        covs[m] = ewma_cov(weekly.iloc[n - window:n], half_life)
    return covs


def backtest(weight_fn, returns, decision_dates, cost=0.0, w_start=None):
    """
    Backtest: target weights set at the end of each decision month τ (data up to τ), held from τ + 1.

    Between decision dates the weights drift, w_i (1 + r_i) / (1 + r_p). Turnover at a rebalancing is
    sum_i |target_i - drifted w_i|; costs = cost x turnover, deducted from the next month's return.

    Parameters
    ----------
    weight_fn : callable
        weight_fn(τ) -> target weights w (pd.Series).
    returns : pd.DataFrame
        Monthly asset returns.
    decision_dates : sequence of pd.Period
        Rebalancing dates; holding runs from the first one + 1 to the last month of returns.
    cost : float, default 0.0
        One-way cost per unit traded.
    w_start : pd.Series, optional
        Holdings before the first trade; if None, the first turnover is NaN and not costed.

    Returns
    -------
    dict
        gross, net (monthly returns), held (weights at the start of each month), target (one row per
        decision date), turnover.
    """
    decisions = set(decision_dates)
    months = returns.loc[min(decision_dates) + 1:].index
    w = None if w_start is None else pd.Series(w_start, index=returns.columns, dtype=float)
    gross, held, target, trades = {}, {}, {}, {}
    for t in months:
        if t - 1 in decisions:
            new = pd.Series(weight_fn(t - 1), index=returns.columns, dtype=float)
            trades[t] = np.nan if w is None else (new - w).abs().sum()
            target[t - 1] = w = new
        else:
            trades[t] = 0.0
        held[t] = w
        gross[t] = w @ returns.loc[t]
        w = w * (1 + returns.loc[t]) / (1 + gross[t])
    gross, trades = pd.Series(gross), pd.Series(trades)
    return {"gross": gross, "net": gross - cost * trades.fillna(0), "held": pd.DataFrame(held).T,
            "target": pd.DataFrame(target).T, "turnover": trades}


def summary_table(results, rf, bench="Market-cap", covs=None, lags=None, periods=12):
    """
    Comparison table of backtests on net returns, one column per strategy.

    Rows: return and risk statistics; active return, tracking error and information ratio vs the
    benchmark; Sharpe difference with the Ledoit-Wolf p-value; Newey-West p-value of the mean active
    return; annualised turnover; average capital ENC_2 of the weights held and, if covs is given,
    average risk ENC_2.

    Parameters
    ----------
    results : dict
        {name: backtest output}.
    rf : pd.Series
        Monthly risk-free rate.
    bench : str, default "Market-cap"
        Name of the benchmark strategy in results.
    covs : dict, optional
        {month: Σ}; risk ENC_2 uses the risk contributions of the weights held in month t under covs[t - 1].
    lags : int, optional
        Newey-West lags for both tests (default as in hac_cov).
    periods : int, default 12
        Periods per year.

    Returns
    -------
    pd.DataFrame
        Rows: statistics; columns: strategies.
    """
    port = pd.DataFrame({k: r["net"] for k, r in results.items()})
    rf = rf.loc[port.index]
    active = port.sub(port[bench], axis=0)
    others = port.columns.drop(bench)
    sr = pd.DataFrame({k: sharpe_diff_test(port[k], port[bench], rf, lags, periods) for k in others})
    nw = pd.DataFrame({k: mean_test_nw(active[k], lags, periods) for k in others})
    rows = {
        "Arithmetic mean (ann.)": ann_mean(port, periods), "Geometric mean (ann.)": (1 + port).prod() ** (periods / len(port)) - 1,
        "Vol (ann.)": ann_vol(port, periods), "Sharpe": sharpe(port, rf, periods), "Skew": port.skew(),
        "Max drawdown": max_drawdown(port), "CVaR 5% (monthly)": cvar_hist(port),
        "Active return vs market-cap (ann.)": ann_mean(active, periods), "Tracking error (ann.)": ann_vol(active, periods),
        "Information ratio": ann_mean(active, periods) / ann_vol(active, periods).replace(0, np.nan),
        "Sharpe difference vs market-cap": sr.loc["SR difference (ann.)"],
        P_ROWS[0]: sr.loc["p-value"], P_ROWS[1]: nw.loc["p-value"],
        "Turnover (ann.)": pd.Series({k: r["turnover"].mean() * periods for k, r in results.items()}),
        "Average capital ENC2": pd.Series({k: enc(r["held"], 2).mean() for k, r in results.items()}),
    }
    if covs is not None:
        rows["Average risk ENC2"] = pd.Series({
            k: enc(pd.DataFrame({t: risk_contributions(r["held"].loc[t], covs[t - 1]) for t in port.index}).T, 2).mean()
            for k, r in results.items()})
    return pd.DataFrame(rows).T[port.columns]


def format_table(table):
    """
    Styler for a summary_table: percentage rows as %, p-values to 3 decimals, other rows to 2 decimals.

    Parameters
    ----------
    table : pd.DataFrame
        Output of summary_table (extra rows allowed).

    Returns
    -------
    pandas Styler
    """
    pct = [r for r in PCT_ROWS if r in table.index]
    p = [r for r in P_ROWS if r in table.index]
    other = table.index.drop(pct + p)
    return (table.style.format("{:.1%}", subset=(pct, slice(None))).format("{:.3f}", subset=(p, slice(None)), na_rep="–")
            .format("{:.2f}", subset=(other, slice(None)), na_rep="–")
            .set_table_styles([{"selector": "th.row_heading", "props": "white-space: nowrap; text-align: left;"}]))


def min_te_weights(cov, w_bench, k):
    """
    Minimum tracking-error weights with a concentration floor, long-only and fully invested.

    min (w - w_b)'Σ(w - w_b) s.t. 1'w = 1, w >= 0, w'w <= 1/k (i.e. ENC_2 >= k); scipy SLSQP with
    analytic gradients, starting from w_b. For k <= ENC_2(w_b) the solution is w_b; for k >= N equal
    weight (the only feasible portfolio) is returned directly.

    Parameters
    ----------
    cov : pd.DataFrame or array
        Covariance matrix Σ.
    w_bench : pd.Series or array
        Benchmark weights w_b.
    k : float
        Floor on ENC_2.

    Returns
    -------
    pd.Series (labelled like cov) or np.ndarray
    """
    c = np.asarray(cov, dtype=float)
    wb = np.asarray(w_bench.reindex(cov.columns) if isinstance(cov, pd.DataFrame) else w_bench, dtype=float)
    n = len(c)
    if k >= n:
        return _as_weights(np.ones(n) / n, cov)
    res = minimize(lambda w: (w - wb) @ c @ (w - wb), wb, jac=lambda w: 2 * c @ (w - wb), method="SLSQP",
                   bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                                {"type": "ineq", "fun": lambda w: 1 / k - w @ w, "jac": lambda w: -2 * w}],
                   options={"ftol": 1e-14, "maxiter": 1_000})
    if not res.success:
        raise RuntimeError(f"Min-TE optimisation failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return _as_weights(w / w.sum(), cov)


def shrunk_mv_weights(cov, w_bench, mu_hat, alpha, delta, k):
    """
    Mean-variance weights with expected returns shrunk towards π, same constraints as min_te_weights.

    max w'μ_α - (δ/2) w'Σw with μ_α = α π + (1 - α) μ̂ and π = δΣw_b, s.t. 1'w = 1, w >= 0,
    ENC_2 >= k; scipy SLSQP from w_b. With α = 1 and a floor that does not bind, the solution is w_b.

    Parameters
    ----------
    cov : pd.DataFrame or array
        Covariance matrix Σ (annualised).
    w_bench : pd.Series or array
        Benchmark weights w_b.
    mu_hat : pd.Series or array
        Estimated expected excess returns μ̂ (annualised).
    alpha : float
        Shrinkage intensity α in [0, 1].
    delta : float
        Risk aversion δ.
    k : float
        Floor on ENC_2.

    Returns
    -------
    pd.Series (labelled like cov) or np.ndarray
    """
    c = np.asarray(cov, dtype=float)
    wb = np.asarray(w_bench.reindex(cov.columns) if isinstance(cov, pd.DataFrame) else w_bench, dtype=float)
    mh = np.asarray(mu_hat.reindex(cov.columns) if isinstance(cov, pd.DataFrame) else mu_hat, dtype=float)
    n = len(c)
    mu = alpha * delta * c @ wb + (1 - alpha) * mh
    if k >= n:
        return _as_weights(np.ones(n) / n, cov)
    # ftol 1e-14 first; if SLSQP stops on precision (rare, objective ~1e-2), retry with 1e-10
    for ftol in (1e-14, 1e-10):
        res = minimize(lambda w: -(w @ mu - delta / 2 * w @ c @ w), wb, jac=lambda w: -(mu - delta * c @ w), method="SLSQP",
                       bounds=[(0, 1)] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                                    {"type": "ineq", "fun": lambda w: 1 / k - w @ w, "jac": lambda w: -2 * w}],
                       options={"ftol": ftol, "maxiter": 1_000})
        if res.success:
            break
    if not res.success:
        raise RuntimeError(f"Shrunk mean-variance optimisation failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return _as_weights(w / w.sum(), cov)


def bayes_stein_alpha(mean, cov, target, T):
    """
    Bayes-Stein shrinkage intensity of Jorion (1986) for a vector of sample means.

    α = (m + 2) / ((m + 2) + T (x̄ - target)'Σ^-1(x̄ - target)), in [0, 1], m assets. Jorion shrinks
    towards the mean of the minimum-variance portfolio; here the target is passed in (π in 04).

    Parameters
    ----------
    mean : array-like
        Sample means x̄, per period.
    cov : array-like
        Covariance matrix Σ, same per-period units.
    target : array-like
        Shrinkage target, same units.
    T : int
        Number of observations.

    Returns
    -------
    float
    """
    dev = np.asarray(mean, dtype=float) - np.asarray(target, dtype=float)
    m = len(dev)
    return (m + 2) / ((m + 2) + T * dev @ np.linalg.solve(np.asarray(cov, dtype=float), dev))


def stationary_bootstrap_indices(n_obs, n_draw, block, rng):
    """
    Row indices for a stationary bootstrap (Politis and Romano 1994).

    Each draw starts a new block at a random row with probability 1 / block and otherwise continues the
    previous block (wrapping around), so the mean block length is `block`.

    Parameters
    ----------
    n_obs : int
        Number of rows to draw from.
    n_draw : int
        Number of indices to return.
    block : float
        Mean block length.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray of int
    """
    starts = rng.integers(n_obs, size=n_draw)
    new_block = rng.random(n_draw) < 1 / block
    idx = np.empty(n_draw, dtype=int)
    idx[0] = starts[0]
    for i in range(1, n_draw):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n_obs
    return idx


def true_metrics(w, w_bench, mu, cov, delta):
    """
    Ex-ante characteristics of weights w under given (true) parameters, annualised.

    Parameters
    ----------
    w : array-like
        Portfolio weights w.
    w_bench : array-like
        Benchmark weights w_b.
    mu : array-like
        Expected excess returns μ.
    cov : array-like
        Covariance matrix Σ.
    delta : float
        Risk aversion δ.

    Returns
    -------
    dict
        active = (w - w_b)'μ, te = sqrt((w - w_b)'Σ(w - w_b)), ir = active / te (NaN if te = 0),
        ce = U(w) = w'μ - (δ/2) w'Σw.
    """
    w, wb, mu, c = (np.asarray(x, dtype=float) for x in (w, w_bench, mu, cov))
    active = (w - wb) @ mu
    te = np.sqrt(max((w - wb) @ c @ (w - wb), 0.0))
    return {"active": active, "te": te, "ir": active / te if te > 1e-12 else np.nan,
            "ce": w @ mu - delta / 2 * w @ c @ w}


def rebalanced_growth(weights, returns, rebalance=13):
    """
    Growth of 1 for each weight vector, rebalanced every `rebalance` periods and drifting in between, no costs.

    Parameters
    ----------
    weights : array-like, n_strategies x N
        Weights restored at each rebalancing.
    returns : array-like, n_periods x N
        Return path; n_periods must be a multiple of `rebalance`.
    rebalance : int, default 13
        Periods between rebalancings (13 weeks = quarterly).

    Returns
    -------
    np.ndarray
        Final wealth per strategy.
    """
    r = np.asarray(returns, dtype=float)
    blocks = (1 + r).reshape(-1, rebalance, r.shape[1]).prod(axis=1)   # gross asset growth per block
    return (blocks @ np.asarray(weights, dtype=float).T).prod(axis=0)
