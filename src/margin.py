"""Cash-only collateral rule for short European puts, inspired by Cboe.
Source: https://www.cboe.com/markets/us/options/margin/strategy-based-margin
This is a simplified model, not a broker margin calculator.
"""
import numpy as np


def _nonnegative(*values):
    arrays = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in values])
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in arrays):
        raise ValueError('Inputs must be finite and non-negative.')
    return arrays


def _output(x):
    return float(x) if np.ndim(x) == 0 else x


def margin_per_put(spot, strike, premium, coefficient=0.15, floor=0.10):
    s, k, p, m, f = _nonnegative(spot, strike, premium, coefficient, floor)
    if np.any((s <= 0) | (k <= 0) | (m > 1) | (f > 1)):
        raise ValueError('Invalid price or margin coefficient.')
    otm = np.maximum(s - k, 0)
    return _output(p + np.maximum(m * s - otm, f * k))


def required_margin(spot, strike, premium, contracts, coefficient=0.15, floor=0.10):
    n, = _nonnegative(contracts)
    return _output(n * margin_per_put(spot, strike, premium, coefficient, floor))


def margin_deficit(cash, requirement):
    c, m = np.broadcast_arrays(np.asarray(cash, dtype=float), np.asarray(requirement, dtype=float))
    if not np.isfinite(c).all() or not np.isfinite(m).all() or np.any(m < 0):
        raise ValueError('Invalid cash or margin requirement.')
    return _output(np.maximum(m - c, 0))


def forced_sale_units(cash, requirement, spot, holdings):
    """Desired sale at current execution price, capped by available holdings.
    This function does not execute a trade or modify a portfolio.
    """
    s, q = _nonnegative(spot, holdings)
    if np.any(s <= 0):
        raise ValueError('Spot must be positive.')
    return _output(np.minimum(margin_deficit(cash, requirement) / s, q))


def portfolio_equity(cash, holdings, spot, short_contracts, premium):
    q, s, n, p = _nonnegative(holdings, spot, short_contracts, premium)
    c = np.asarray(cash, dtype=float)
    if not np.isfinite(c).all() or np.any(s <= 0):
        raise ValueError('Invalid cash or spot.')
    return _output(c + q * s - n * p)
