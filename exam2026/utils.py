"""
Helper functions for the exam notebooks.
"""

import numpy as np
import pandas as pd


def enc(weights, alpha=1):
    """
    Effective number of constituents (Hill number) of a set of portfolio weights.

    alpha=1: exp of the entropy, exp(-sum w ln w)
    alpha=2: inverse Herfindahl-Hirschman index, 1 / sum w^2
    other alpha: (sum w^alpha)^(1 / (1 - alpha))

    Parameters
    ----------
    weights : pd.DataFrame, pd.Series or array
        Weights summing to one. A DataFrame is treated as one portfolio per row;
        missing weights are ignored.
    alpha : float
        Order of the diversity measure.

    Returns
    -------
    pd.Series (for a DataFrame), else float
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
    """Annualised arithmetic mean return (monthly returns: x 12)."""
    return returns.mean() * periods


def ann_vol(returns, periods=12):
    """Annualised volatility (monthly returns: x sqrt(12))."""
    return returns.std() * np.sqrt(periods)


def sharpe(returns, rf, periods=12):
    """Annualised Sharpe ratio of returns in excess of the risk-free rate rf."""
    excess = returns.sub(rf, axis=0)
    return ann_mean(excess, periods) / ann_vol(excess, periods)


def max_drawdown(returns):
    """Maximum drawdown of the cumulative return index (negative number)."""
    index = (1 + returns).cumprod()
    peak = index.cummax().clip(lower=1)  # the index starts at 1 before the first return
    return (index / peak - 1).min()


def var_hist(returns, level=0.05):
    """Historical Value-at-Risk at the given level, reported as a positive loss."""
    return -returns.quantile(level)


def cvar_hist(returns, level=0.05):
    """Historical Conditional VaR (expected shortfall), reported as a positive loss."""
    if isinstance(returns, pd.DataFrame):
        return returns.apply(cvar_hist, level=level)
    return -returns[returns <= returns.quantile(level)].mean()


def downside_deviation(r, threshold=0.0):
    """Downside deviation sqrt(mean(min(r - threshold, 0)^2)) of returns over all periods (not annualised)."""
    return np.sqrt((np.minimum(np.asarray(r, dtype=float) - threshold, 0) ** 2).mean())


def corr_ttest(x, y):
    """
    Pearson correlation with a two-sided t-test of zero correlation.

    t = r sqrt(n - 2) / sqrt(1 - r^2), with n - 2 degrees of freedom. Pairs with a missing
    value are dropped. Assumes independent observations (no overlap, no autocorrelation).
    Returns a Series: r, n, t, p-value.
    """
    from scipy import stats

    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    r = xy.corr().iloc[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    return pd.Series({"r": r, "n": n, "t": t, "p-value": p})


def corr_ttest_bartlett(x, y):
    """
    Correlation t-test with Bartlett's effective sample size for two autocorrelated series.

    n_eff = n (1 - rho_x rho_y) / (1 + rho_x rho_y), with rho the lag-1 autocorrelations
    (AR(1) approximation). Same t-test as corr_ttest with n_eff in place of n.
    Approximate. Returns a Series: n_eff, p-value (NaN if n_eff <= 2).
    """
    from scipy import stats

    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    r = xy.corr().iloc[0, 1]
    rho = xy.iloc[:, 0].autocorr() * xy.iloc[:, 1].autocorr()
    n_eff = n * (1 - rho) / (1 + rho)
    if n_eff <= 2:
        return pd.Series({"n_eff": n_eff, "p-value": np.nan})
    t = r * np.sqrt((n_eff - 2) / (1 - r ** 2))
    return pd.Series({"n_eff": n_eff, "p-value": 2 * stats.t.sf(abs(t), n_eff - 2)})


def hac_cov(x, lags=None):
    """
    Newey-West (Bartlett kernel) long-run covariance of the columns of x (T x k), demeaned.

    Psi = Gamma_0 + sum_{j=1..L} (1 - j / (L + 1)) (Gamma_j + Gamma_j'), Gamma_j = sum_t x_t x_{t-j}' / T.
    Default lag L = floor(4 (T / 100)^(2/9)).
    """
    x = np.asarray(x, dtype=float)
    x = (x - x.mean(axis=0)).reshape(len(x), -1)
    T = len(x)
    if lags is None:
        lags = int(4 * (T / 100) ** (2 / 9))
    psi = x.T @ x / T
    for j in range(1, lags + 1):
        gamma = x[j:].T @ x[:-j] / T
        psi += (1 - j / (lags + 1)) * (gamma + gamma.T)
    return psi


def mean_test_nw(x, lags=None, periods=12):
    """
    Newey-West t-test of H0: mean = 0 (e.g. mean active return). Returns a Series:
    annualised mean, t, two-sided p-value (normal).
    """
    from scipy import stats

    x = pd.Series(x).dropna()
    t = x.mean() / np.sqrt(hac_cov(x, lags)[0, 0] / len(x))
    return pd.Series({"mean (ann.)": x.mean() * periods, "t": t, "p-value": 2 * stats.norm.sf(abs(t))})


def sharpe_diff_test(r1, r2, rf, lags=None, periods=12):
    """
    Ledoit-Wolf (2008) HAC test of H0: Sharpe(r1) = Sharpe(r2), on excess returns over rf.

    Delta method on the first and second moments v = (mu1, mu2, g1, g2), g = E[r^2]:
    SR_i = mu_i / sqrt(g_i - mu_i^2), se = sqrt(grad' Psi grad / T), Psi = hac_cov of
    (r1 - mu1, r2 - mu2, r1^2 - g1, r2^2 - g2). Ledoit-Wolf use a prewhitened kernel for Psi;
    here Psi is the Newey-West (Bartlett) estimate. Returns a Series: SR difference (ann.),
    t, two-sided p-value (normal).
    """
    from scipy import stats

    x = pd.concat([r1, r2], axis=1).sub(rf, axis=0).dropna().to_numpy()
    mu, g = x.mean(axis=0), (x ** 2).mean(axis=0)
    var = g - mu ** 2
    diff = mu[0] / np.sqrt(var[0]) - mu[1] / np.sqrt(var[1])
    grad = np.array([g[0] / var[0] ** 1.5, -g[1] / var[1] ** 1.5,
                     -mu[0] / (2 * var[0] ** 1.5), mu[1] / (2 * var[1] ** 1.5)])
    psi = hac_cov(np.column_stack([x, x ** 2]), lags)
    t = diff / np.sqrt(grad @ psi @ grad / len(x))
    return pd.Series({"SR difference (ann.)": diff * np.sqrt(periods), "t": t, "p-value": 2 * stats.norm.sf(abs(t))})


def ewma_cov(returns, half_life=104, periods=52):
    """
    EWMA covariance matrix of a window of returns, annualised.

    Exponential weights with the given half-life, newest observation weighted most,
    normalised to sum to one. Returns are demeaned with the weighted mean.
    Weekly returns: periods=52.
    """
    x = np.asarray(returns, dtype=float)
    w = 0.5 ** (np.arange(len(x))[::-1] / half_life)
    w /= w.sum()
    dev = x - w @ x
    cov = (w[:, None] * dev).T @ dev * periods
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
    return cov


def risk_contributions(weights, cov):
    """
    Euler decomposition of portfolio volatility: relative risk contributions,
    w_i * (cov @ w)_i / (w' cov w), which sum to one.
    """
    w, c = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    rc = w * (c @ w) / (w @ c @ w)
    if isinstance(weights, pd.Series):
        return pd.Series(rc, index=weights.index)
    return rc


def diversification_ratio(weights, cov):
    """Diversification ratio: sum(w_i * sigma_i) / portfolio volatility."""
    w, c = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return (w @ np.sqrt(np.diag(c))) / np.sqrt(w @ c @ w)


def turnover(weights, returns, periods=12):
    """
    Annualised average turnover of a rebalanced portfolio.

    weights: target weights held over each period (DataFrame aligned with returns,
             or a Series of constant weights). returns: asset returns per period.
    Drifted weight at the end of period t: w_i (1 + r_i) / (1 + r_p) (as in the 2022 exam).
    Turnover at t+1 = sum_i |target weight at t+1 - drifted weight at end of t|.
    """
    if isinstance(weights, pd.Series):
        weights = pd.DataFrame([weights] * len(returns), index=returns.index)
    port = (weights * returns).sum(axis=1)
    drifted = (weights * (1 + returns)).div(1 + port, axis=0)
    monthly = (weights - drifted.shift(1)).abs().sum(axis=1).iloc[1:]
    return monthly.mean() * periods


def _as_weights(w, cov):
    """Return weights as a Series labelled like cov (if cov is a DataFrame), else an array."""
    if isinstance(cov, pd.DataFrame):
        return pd.Series(w, index=cov.columns)
    return w


def inverse_vol_weights(cov):
    """Inverse-volatility weights: w_i proportional to 1 / sigma_i."""
    inv_vol = 1 / np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    return _as_weights(inv_vol / inv_vol.sum(), cov)


def erc_weights(cov):
    """
    Equal risk contribution (risk parity) weights, long-only and fully invested.

    Solves the convex problem min 0.5 y' cov y - (1/n) sum ln y_i for y > 0 by cyclical
    coordinate descent (each y_i has a closed-form update), then w = y / sum(y), which
    gives equal contributions w_i (cov w)_i.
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
    """Minimum-variance weights, long-only and fully invested (scipy SLSQP)."""
    from scipy.optimize import minimize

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
    EWMA covariance (ewma_cov, annualised) at each month-end in months: the last `window`
    weekly returns ending on or before the month-end. Returns a dict {month: DataFrame}.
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
    Backtest of a strategy that sets target weights at the end of each decision month tau,
    using only information up to tau, and holds them from month tau + 1.

    weight_fn(tau) -> target weights (Series). returns: monthly asset returns.
    Holding period: from decision_dates[0] + 1 to the last month of returns. Between
    decision dates, weights drift with returns: w_i (1 + r_i) / (1 + r_p).
    Turnover at a rebalancing = sum_i |target_i - drifted weight_i| (NaN for the first
    trade if w_start, the holdings before it, is None). Costs: cost x turnover,
    deducted from the return of the month after the trade.

    Returns a dict: gross, net (Series of monthly returns), held (weights at the start of
    each month, DataFrame), target (DataFrame, one row per decision date), turnover (Series).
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


PCT_ROWS = ["Arithmetic mean (ann.)", "Geometric mean (ann.)", "Vol (ann.)", "Max drawdown", "CVaR 5% (monthly)",
            "Active return vs market-cap (ann.)", "Tracking error (ann.)", "Turnover (ann.)"]
P_ROWS = ["p-value: Sharpe difference (Ledoit-Wolf HAC)", "p-value: active return (Newey-West)"]


def summary_table(results, rf, bench="Market-cap", covs=None, lags=None, periods=12):
    """
    Comparison table of backtests (net returns), one column per strategy.

    results: {name: backtest output}; bench: the name of the benchmark strategy.
    Return and risk statistics, active return, tracking error and information ratio vs the
    benchmark, Sharpe difference vs the benchmark with the Ledoit-Wolf HAC p-value, the
    Newey-West p-value of mean active return, annualised turnover, and average ENC2 of
    the weights held (capital; risk if covs is given: risk contributions of the weights
    held in month t with covs[t - 1]).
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
    """Styler for a summary_table: percentages as %, p-values to 3 decimals, other ratios to 2 decimals."""
    pct = [r for r in PCT_ROWS if r in table.index]
    p = [r for r in P_ROWS if r in table.index]
    other = table.index.drop(pct + p)
    return (table.style.format("{:.1%}", subset=(pct, slice(None))).format("{:.3f}", subset=(p, slice(None)), na_rep="–")
            .format("{:.2f}", subset=(other, slice(None)), na_rep="–")
            .set_table_styles([{"selector": "th.row_heading", "props": "white-space: nowrap; text-align: left;"}]))


def min_te_weights(cov, w_bench, k):
    """
    Minimum tracking-error weights with a concentration floor, long-only and fully invested
    (scipy SLSQP, analytic gradients, starting from the benchmark):

        min (w - w_b)' cov (w - w_b)  s.t.  sum(w) = 1,  w >= 0,  w'w <= 1/k  (i.e. ENC2 >= k)

    For k <= ENC2(w_b) the solution is w_b. For k >= n the only feasible portfolio is
    equal weight, which is returned directly (SLSQP is unreliable on a single-point feasible set).
    """
    from scipy.optimize import minimize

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
    Mean-variance weights with expected returns shrunk towards the benchmark-implied returns,
    same constraints as min_te_weights (scipy SLSQP, analytic gradients, starting from the benchmark):

        max w' mu_a - (delta / 2) w' cov w,  mu_a = alpha pi + (1 - alpha) mu_hat,  pi = delta cov w_b

    pi is the reverse-optimised (equilibrium) excess return of the benchmark; with alpha = 1 and a
    floor that does not bind, the solution is w_b. mu_hat: estimated excess returns (annualised).
    """
    from scipy.optimize import minimize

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
    Bayes-Stein shrinkage intensity for a vector of sample means (Jorion 1986):

        alpha = (m + 2) / ((m + 2) + T (mean - target)' cov^-1 (mean - target)),  in [0, 1].

    mean, cov and target in the same per-period units; T observations; m assets.
    Jorion shrinks towards the mean of the minimum-variance portfolio; here the target is passed in.
    """
    dev = np.asarray(mean, dtype=float) - np.asarray(target, dtype=float)
    m = len(dev)
    return (m + 2) / ((m + 2) + T * dev @ np.linalg.solve(np.asarray(cov, dtype=float), dev))


def stationary_bootstrap_indices(n_obs, n_draw, block, rng):
    """
    Row indices for a stationary bootstrap (Politis and Romano 1994): blocks start at random rows,
    each block continues with probability 1 - 1/block (mean block length `block`), wrapping around.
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
    Ex-ante characteristics of weights w under given (true) parameters, annualised:
    expected active return (w - w_b)' mu, tracking error, information ratio (NaN if TE = 0),
    and certainty equivalent U(w) = w' mu - (delta / 2) w' cov w.
    """
    w, wb, mu, c = (np.asarray(x, dtype=float) for x in (w, w_bench, mu, cov))
    active = (w - wb) @ mu
    te = np.sqrt(max((w - wb) @ c @ (w - wb), 0.0))
    return {"active": active, "te": te, "ir": active / te if te > 1e-12 else np.nan,
            "ce": w @ mu - delta / 2 * w @ c @ w}


def rebalanced_growth(weights, returns, rebalance=13):
    """
    Growth of 1 over a return path (n_weeks x n_assets) for each weight vector in `weights`
    (n_strategies x n_assets): rebalanced to the weights every `rebalance` weeks, drifting in
    between (buy-and-hold within each block), no costs. n_weeks must be a multiple of `rebalance`.
    """
    r = np.asarray(returns, dtype=float)
    blocks = (1 + r).reshape(-1, rebalance, r.shape[1]).prod(axis=1)   # gross asset growth per block
    return (blocks @ np.asarray(weights, dtype=float).T).prod(axis=0)
