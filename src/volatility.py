"""Exponentially weighted moving average (EWMA) of daily squared returns.
"""
import math
import numpy as np


def initial_daily_variance(annual_volatility, trading_days=252):
    if not math.isfinite(annual_volatility) or annual_volatility < 0 or trading_days <= 0:
        raise ValueError('Invalid volatility or trading day count.')
    return annual_volatility**2 / trading_days


def update_variance(previous_variance, log_return, decay=0.94):
    if not all(math.isfinite(x) for x in (previous_variance, log_return, decay)):
        raise ValueError('EWMA inputs must be finite.')
    if previous_variance < 0 or not 0 <= decay < 1:
        raise ValueError('Invalid variance or decay.')
    return decay * previous_variance + (1 - decay) * log_return**2


def annualized_volatility(daily_variance, trading_days=252):
    if not math.isfinite(daily_variance) or daily_variance < 0 or trading_days <= 0:
        raise ValueError('Invalid variance or trading day count.')
    return math.sqrt(trading_days * daily_variance)


def ewma_path(log_returns, initial_annual_volatility, decay=0.94, trading_days=252):
    """Return T+1 annual volatilities: initial value, then after each return.
    Value at index t uses only the first t returns, never a future return.
    """
    returns = np.asarray(log_returns, dtype=float)
    if returns.ndim != 1:
        raise ValueError('Expected a one-dimensional return series.')
    variance = initial_daily_variance(initial_annual_volatility, trading_days)
    out = [annualized_volatility(variance, trading_days)]
    for ret in returns:
        variance = update_variance(variance, float(ret), decay)
        out.append(annualized_volatility(variance, trading_days))
    return np.asarray(out)
