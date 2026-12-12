"""European Black-Scholes pricing without dividends, per unit of underlying.
Source: Black & Scholes (1973), https://doi.org/10.1086/260062.
"""
import numpy as np
from scipy.special import ndtr


def _inputs(spot, strike, tau, rate, sigma):
    s, k, t, r, v = np.broadcast_arrays(*[np.asarray(x, dtype=float)
                                         for x in (spot, strike, tau, rate, sigma)])
    if not all(np.isfinite(x).all() for x in (s, k, t, r, v)):
        raise ValueError('Pricing inputs must be finite.')
    if np.any((s <= 0) | (k <= 0) | (t < 0) | (v < 0)):
        raise ValueError('Spot and strike must be positive; maturity and volatility non-negative.')
    return s, k, t, r, v


def _output(x):
    return float(x) if np.ndim(x) == 0 else x


def _d_values(s, k, t, r, v):
    root_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * v**2) * t) / (v * root_t)
    return d1, d1 - v * root_t


def _price(spot, strike, tau, rate, sigma, is_put):
    s, k, t, r, v = _inputs(spot, strike, tau, rate, sigma)
    discounted_k = k * np.exp(-r * t)
    out = np.array(np.maximum(discounted_k - s if is_put else s - discounted_k, 0.0))
    live = (t > 0) & (v > 0)
    if np.any(live):
        sl, kl, tl, rl, vl = (x[live] for x in (s, k, t, r, v))
        d1, d2 = _d_values(sl, kl, tl, rl, vl)
        dk = discounted_k[live]
        p = dk * ndtr(-d2) - sl * ndtr(-d1) if is_put else sl * ndtr(d1) - dk * ndtr(d2)
        out[live] = np.maximum(p, 0.0)
    return _output(out)


def put_price(spot, strike, tau, rate, sigma):
    return _price(spot, strike, tau, rate, sigma, True)


def call_price(spot, strike, tau, rate, sigma):
    return _price(spot, strike, tau, rate, sigma, False)


def put_payoff(spot, strike):
    return put_price(spot, strike, 0.0, 0.0, 0.0)


def put_greeks(spot, strike, tau, rate, sigma):
    """Long put Greeks; theta per year, vega/rho per unit change, not per 1%.

    At zero maturity or volatility the regular Greek formulas are not used.
    A short position has the opposite sign for every Greek.
    """
    s, k, t, r, v = _inputs(spot, strike, tau, rate, sigma)
    if np.any((t <= 0) | (v <= 0)):
        raise ValueError('Regular Greeks require positive maturity and volatility.')
    d1, d2 = _d_values(s, k, t, r, v)
    density = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
    dk = k * np.exp(-r * t)
    root_t = np.sqrt(t)
    return {name: _output(value) for name, value in {
        'delta': ndtr(d1) - 1,
        'gamma': density / (s * v * root_t),
        'vega': s * density * root_t,
        'theta': -s * density * v / (2 * root_t) + r * dk * ndtr(-d2),
        'rho': -t * dk * ndtr(-d2),
    }.items()}
