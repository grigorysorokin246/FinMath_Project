"""Run-level metrics fixed in docs/hypotheses.md.
"""
import numpy as np
from scipy.stats import kurtosis


def expected_shortfall(returns, tail_probability=0.05):
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or not 0 < tail_probability <= 1:
        raise ValueError('Invalid returns or tail probability.')
    n = int(np.ceil(tail_probability*len(r)))
    return -float(np.sort(r)[:n].mean())


def maximum_drawdown(prices):
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Invalid price path.')
    return float(np.max(1-p/np.maximum.accumulate(p)))


def summarize_run(result, tail_probability=0.05):
    p = result.retained
    r = p.log_return
    prices = result.path.price.iloc[result.config.burn_in:]
    return dict(seed=result.seed, margin_coefficient=result.config.margin_coefficient,
                observations=len(p), mean_daily_log_return=float(r.mean()),
                annualized_volatility=float(r.std(ddof=1)*np.sqrt(result.config.trading_days)),
                absolute_return_acf_1=float(r.abs().autocorr()),
                return_acf_1=float(r.autocorr()),
                excess_kurtosis=float(kurtosis(r, fisher=True, bias=False)),
                expected_shortfall_95=expected_shortfall(r, tail_probability),
                maximum_drawdown=maximum_drawdown(prices),
                forced_liquidation_volume=float(p.forced_sales.sum()/result.initial_holdings),
                forced_sales_units=float(p.forced_sales.sum()),
                margin_sales_units=float(p.margin_sales.sum()),
                expiry_sales_units=float(p.expiry_sales.sum()),
                margin_calls=int(p.margin_calls.sum()),
                mean_active_contracts=float(p.active_contracts.mean()),
                issued_contracts=int(p.issued_contracts.sum()),
                closed_contracts=int(p.closed_contracts.sum()),
                new_defaults=int(p.new_defaults.sum()))
