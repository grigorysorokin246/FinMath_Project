"""Execution, cash-settled options and cash-only margin enforcement.
"""
from dataclasses import dataclass
import numpy as np
from .option_pricing import put_price
from .margin import required_margin, forced_sale_units

TOL = 1e-9


@dataclass
class Counterparty:
    """External residual liquidity supplier and long-option counterparty.
    Negative cash/inventory is allowed only for this external entity.
    """
    cash: float = 0.0
    holdings: float = 0.0
    unpaid_claims: float = 0.0


def execute_orders(a, cp, orders, spot):
    """All executable orders fill at the current quote; residual is external."""
    orders = np.asarray(orders, dtype=float)
    if orders.shape != a.cash.shape or not np.isfinite(orders).all() or not np.isfinite(spot) or spot <= 0:
        raise ValueError('Invalid orders or execution price.')
    if np.any(a.cash-orders*spot < -TOL) or np.any(a.holdings+orders < -TOL):
        raise ValueError('Order violates portfolio constraints.')
    a.cash -= orders*spot
    a.holdings += orders
    cp.cash += float(orders.sum()*spot)
    cp.holdings -= float(orders.sum())
    return orders


def update_price(spot, net_order, reference_units, impact):
    """Log-linear residual price impact; no direct shock to the market quote."""
    if not all(np.isfinite(x) for x in (spot, net_order, reference_units, impact)) or spot <= 0 or reference_units <= 0 or impact <= 0:
        raise ValueError('Invalid price-impact inputs.')
    new_price = spot*np.exp(impact*net_order/reference_units)
    if not np.isfinite(new_price) or new_price <= 0:
        raise FloatingPointError('Non-finite market price.')
    return float(new_price)


def mark_options(a, cfg, spot, sigma, day):
    premium = np.zeros(len(a.cash))
    live = a.contracts > 0
    if live.any():
        premium[live] = put_price(spot, a.strike[live],
                                  np.maximum(a.expiry[live]-day, 0)/cfg.trading_days,
                                  cfg.risk_free_rate, sigma)
    margin = required_margin(spot, a.strike, premium, a.contracts,
                             cfg.margin_coefficient, cfg.margin_floor)
    return premium, margin


def issue_options(a, cp, cfg, spot, sigma, day, eligible, maturities=None, strict=False):
    """One normalized European put per eligible writer; no forced sale to open."""
    ids = np.flatnonzero(eligible & a.writers & ~a.defaulted & (a.contracts == 0))
    if not len(ids):
        return 0
    days = np.full(len(ids), cfg.maturity_days, dtype=int) if maturities is None else np.asarray(maturities, dtype=int)
    if days.shape != ids.shape or np.any(days <= 0):
        raise ValueError('Invalid maturities.')
    strike = spot*cfg.strike_to_spot
    p = put_price(spot, strike, days/cfg.trading_days, cfg.risk_free_rate, sigma)
    req = required_margin(spot, strike, p, 1, max(cfg.margin_coefficient, .30) if strict else cfg.margin_coefficient, cfg.margin_floor)
    feasible = a.cash[ids]+p >= req-TOL
    if strict and not feasible.all():
        raise ValueError('Initial portfolios must satisfy the strictest margin.')
    ids, days, p = ids[feasible], days[feasible], p[feasible]
    a.cash[ids] += p
    cp.cash -= float(p.sum())
    a.contracts[ids] = 1
    a.strike[ids] = strike
    a.expiry[ids] = day+days
    return len(ids)


def _close_positions(a, cp, spot, premium, mask):
    """Sell underlying to fund payoff/buyback, pay what is owed, record default."""
    obligation = np.where(mask, a.contracts*premium, 0.0)
    sale = np.where(mask, np.minimum(np.maximum(obligation-a.cash, 0)/spot, a.holdings), 0.0)
    execute_orders(a, cp, -sale, spot)
    paid = np.minimum(obligation, np.maximum(a.cash, 0))
    a.cash -= paid
    cp.cash += float(paid.sum())
    shortfall = obligation-paid
    cp.unpaid_claims += float(shortfall.sum())
    a.defaulted |= mask & (shortfall > TOL)
    a.contracts[mask] = 0
    return sale, float(paid.sum()), int((shortfall > TOL).sum())


def enforce_obligations(a, cp, cfg, spot, sigma, day):
    """Expiry first, then margin sales, then close still-underfunded positions."""
    premium, _ = mark_options(a, cfg, spot, sigma, day)
    expired = (a.contracts > 0) & (a.expiry <= day)
    expiry_sale, settlement, defaults_expiry = _close_positions(a, cp, spot, premium, expired)
    premium, req = mark_options(a, cfg, spot, sigma, day)
    calls = (a.contracts > 0) & (req-a.cash > TOL)
    deficit = float(np.maximum(req[calls]-a.cash[calls], 0).sum())
    margin_sale = np.where(calls, forced_sale_units(a.cash, req, spot, a.holdings), 0.0)
    execute_orders(a, cp, -margin_sale, spot)
    close = (a.contracts > 0) & (req-a.cash > TOL)
    close_sale, buyback, defaults_close = _close_positions(a, cp, spot, premium, close)
    forced = expiry_sale+margin_sale+close_sale
    return forced, close, {
        'margin_calls': int(calls.sum()), 'margin_deficit': deficit,
        'expired_contracts': int(expired.sum()), 'closed_contracts': int(close.sum()),
        'new_defaults': defaults_expiry+defaults_close,
        'expiry_sales': float(expiry_sale.sum()),
        'margin_sales': float(margin_sale.sum()+close_sale.sum()),
        'settlement_paid': settlement, 'buyback_paid': buyback,
    }
