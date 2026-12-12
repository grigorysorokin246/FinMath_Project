"""Heterogeneous agents and portfolio-constrained order generation.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Agents:
    kind: np.ndarray
    cash: np.ndarray
    holdings: np.ndarray
    strength: np.ndarray
    scale: np.ndarray
    contracts: np.ndarray
    strike: np.ndarray
    expiry: np.ndarray
    defaulted: np.ndarray

    @property
    def writers(self):
        return self.kind == 'put_writer'


def initialize_agents(cfg, rng):
    kind = np.repeat(['fundamentalist', 'momentum', 'noise', 'put_writer'],
                     [cfg.fundamentalists, cfg.momentum_traders,
                      cfg.noise_traders, cfg.put_writers])
    n = len(kind)
    writers = kind == 'put_writer'
    cash = np.where(writers, cfg.writer_initial_cash, cfg.trader_initial_cash).astype(float)
    cash[writers] *= rng.uniform(1-cfg.writer_cash_dispersion,
                                1+cfg.writer_cash_dispersion, writers.sum())
    holdings = np.where(writers, cfg.writer_initial_units, cfg.trader_initial_units).astype(float)
    strength = rng.uniform(1-cfg.heterogeneity, 1+cfg.heterogeneity, n)
    return Agents(kind, cash, holdings, strength, holdings.copy(),
                  np.zeros(n, dtype=int), np.full(n, cfg.initial_price),
                  np.zeros(n, dtype=int), np.zeros(n, dtype=bool))


def constrain_orders(desired, cash, holdings, spot, reserved_cash=0.0):
    """No borrowing or short selling; cash collateral cannot fund purchases."""
    return np.clip(desired, -holdings, np.maximum(cash-reserved_cash, 0)/spot)


def desired_orders(agents, cfg, spot, fundamental, past_price, noise, margin, premium):
    """Signed orders in units of underlying, before portfolio constraints."""
    a = agents
    out = np.zeros(len(a.cash))
    f = a.kind == 'fundamentalist'
    m = a.kind == 'momentum'
    n = a.kind == 'noise'
    w = a.writers & ~a.defaulted
    out[f] = cfg.fundamental_strength*a.strength[f]*a.scale[f]*np.log(fundamental/spot)
    out[m] = cfg.momentum_strength*a.strength[m]*a.scale[m]*np.log(spot/past_price)
    out[n] = cfg.noise_strength*a.strength[n]*a.scale[n]*noise[n]
    ordinary = ~a.writers
    target = cfg.trader_stock_fraction*(a.cash[ordinary]+a.holdings[ordinary]*spot)/spot
    out[ordinary] += cfg.trader_rebalance_speed*(target-a.holdings[ordinary])
    equity = a.cash[w] + a.holdings[w]*spot - a.contracts[w]*premium[w]
    target = cfg.writer_stock_fraction*np.maximum(equity, 0)/spot
    out[w] = cfg.writer_rebalance_speed*(target-a.holdings[w])
    if cfg.writer_cash_buffer_fraction is not None:
        strike = spot*cfg.strike_to_spot
        opening_collateral = max(cfg.margin_coefficient*spot-max(spot-strike, 0),
                                 cfg.margin_floor*strike)
        reserve = np.where(a.contracts[w] > 0, margin[w], opening_collateral)
        target_cash = reserve + cfg.writer_cash_buffer_fraction*spot
        out[w] = cfg.writer_rebalance_speed*(a.cash[w]-target_cash)/spot
        flat = w & (a.contracts == 0)
        margin = margin.copy()
        margin[flat] = opening_collateral
    cap = cfg.max_order_fraction*a.scale
    out = np.clip(out, -cap, cap)
    out[a.defaulted] = 0
    return constrain_orders(out, a.cash, a.holdings, spot, margin)
