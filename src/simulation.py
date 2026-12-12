"""Daily agent-based market simulation; no calibration or hypothesis testing.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .agents import initialize_agents, desired_orders
from .market import Counterparty, issue_options, mark_options, enforce_obligations, execute_orders, update_price
from .option_pricing import put_greeks
from .volatility import initial_daily_variance, update_variance, annualized_volatility


@dataclass
class SimulationResult:
    path: pd.DataFrame
    initial_holdings: float
    seed: int
    config: object
    final_agents: pd.DataFrame

    @property
    def retained(self):
        return self.path.iloc[self.config.burn_in+1:].copy()


def validate_config(cfg):
    counts = [cfg.fundamentalists, cfg.momentum_traders, cfg.noise_traders, cfg.put_writers]
    if any(n <= 0 for n in counts) or cfg.steps <= cfg.burn_in or cfg.burn_in < 0 or cfg.momentum_lookback < 1:
        raise ValueError('Invalid population or simulation horizon.')
    positive = [cfg.initial_price, cfg.trading_days, cfg.maturity_days, cfg.strike_to_spot,
                cfg.trader_initial_units, cfg.writer_initial_units, cfg.price_impact, cfg.max_order_fraction]
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        raise ValueError('Invalid positive parameter.')
    nonnegative = [cfg.trader_initial_cash, cfg.writer_initial_cash, cfg.initial_annual_volatility,
                   cfg.fundamental_daily_volatility, cfg.fundamental_strength, cfg.momentum_strength, cfg.noise_strength]
    if any(not np.isfinite(x) or x < 0 for x in nonnegative):
        raise ValueError('Invalid nonnegative parameter.')
    if cfg.writer_cash_buffer_fraction is not None and not 0 <= cfg.writer_cash_buffer_fraction <= 1:
        raise ValueError("Invalid writer cash buffer fraction.")
    fractions = [cfg.margin_coefficient, cfg.margin_floor, cfg.writer_stock_fraction,
                 cfg.writer_rebalance_speed, cfg.trader_stock_fraction, cfg.trader_rebalance_speed, cfg.heterogeneity, cfg.writer_cash_dispersion]
    if any(not 0 <= x <= 1 for x in fractions) or not 0 <= cfg.ewma_decay < 1:
        raise ValueError('Invalid fraction.')


def simulate(cfg, seed):
    """One independent path. Row 0 is the initial state, rows 1..T are daily steps.
    Flow columns refer to trades at the opening quote; prices and volatility
    are end-of-step values. Options expiring at the terminal quote are marked
    at payoff; no additional trading step is performed.
    """
    validate_config(cfg)
    init_rng, fundamental_rng, noise_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    a = initialize_agents(cfg, init_rng)
    cp = Counterparty()
    spot = fundamental = cfg.initial_price
    variance = initial_daily_variance(cfg.initial_annual_volatility, cfg.trading_days)
    sigma = cfg.initial_annual_volatility
    total_cash = float(a.cash.sum())
    initial_holdings = float(a.holdings.sum())
    maturity = np.resize(np.arange(1, cfg.maturity_days+1), cfg.put_writers)
    init_rng.shuffle(maturity)
    issue_options(a, cp, cfg, spot, sigma, 0, a.writers, maturity, strict=True)
    prices = [spot]
    rows = []

    def record(day, execution_price, ret, forced, voluntary, events, issued):
        premium, requirement = mark_options(a, cfg, spot, sigma, day)
        live = (a.contracts > 0) & (a.expiry > day)
        greeks = dict(short_delta=0., short_gamma=0., short_vega=0.)
        if live.any() and sigma > 0:
            g = put_greeks(spot, a.strike[live], (a.expiry[live]-day)/cfg.trading_days,
                           cfg.risk_free_rate, sigma)
            greeks = {'short_'+k: -float(np.sum(a.contracts[live]*g[k])) for k in ('delta','gamma','vega')}
        equity = a.cash+a.holdings*spot-a.contracts*premium
        cash_error = float(a.cash.sum()+cp.cash-total_cash)
        holdings_error = float(a.holdings.sum()+cp.holdings-initial_holdings)
        if abs(cash_error) > 1e-6*max(1,total_cash) or abs(holdings_error) > 1e-8*initial_holdings:
            raise AssertionError('Conservation check failed.')
        if np.any(a.cash < -1e-7) or np.any(a.holdings < -1e-7):
            raise AssertionError('Negative agent cash or holdings.')
        rows.append(dict(day=day, price=spot, execution_price=execution_price,
                         fundamental=fundamental, log_return=ret, annual_volatility=sigma,
                         forced_sales=float(forced.sum()), voluntary_net=float(voluntary.sum()),
                         net_order=float(voluntary.sum()-forced.sum()),
                         agent_turnover=float(np.abs(voluntary).sum()+forced.sum()),
                         fundamentalist_net=float(voluntary[a.kind=='fundamentalist'].sum()),
                         momentum_net=float(voluntary[a.kind=='momentum'].sum()),
                         noise_net=float(voluntary[a.kind=='noise'].sum()),
                         writer_voluntary_net=float(voluntary[a.writers].sum()),
                         active_contracts=int(a.contracts.sum()), issued_contracts=issued,
                         cumulative_defaults=int(a.defaulted.sum()), writer_equity=float(equity[a.writers].sum()),
                         agent_cash=float(a.cash.sum()), agent_holdings=float(a.holdings.sum()),
                         external_cash=cp.cash, external_holdings=cp.holdings,
                         unpaid_claims=cp.unpaid_claims, cash_error=cash_error, holdings_error=holdings_error,
                         option_liability=float(np.sum(a.contracts*premium)),
                         end_margin_requirement=float(requirement[live].sum()),
                         end_margin_deficit=float(np.maximum(requirement[live]-a.cash[live],0).sum()),
                         **greeks, **events))

    zero = np.zeros(cfg.n_agents)
    empty_events = dict(margin_calls=0, margin_deficit=0., expired_contracts=0, closed_contracts=0,
                        new_defaults=0, expiry_sales=0., margin_sales=0., settlement_paid=0., buyback_paid=0.)
    record(0, spot, np.nan, zero, zero, empty_events, int(a.contracts.sum()))
    for t in range(cfg.steps):
        fundamental *= np.exp(cfg.fundamental_drift+cfg.fundamental_daily_volatility*fundamental_rng.normal())
        noise = noise_rng.normal(size=cfg.n_agents)
        forced, closed, events = enforce_obligations(a, cp, cfg, spot, sigma, t)
        issued = issue_options(a, cp, cfg, spot, sigma, t, ~closed)
        premium, margin = mark_options(a, cfg, spot, sigma, t)
        past = prices[max(0,t-cfg.momentum_lookback)]
        voluntary = desired_orders(a, cfg, spot, fundamental, past, noise, margin, premium)
        execute_orders(a, cp, voluntary, spot)
        if np.any((a.contracts > 0) & (a.cash < margin-1e-7)):
            raise AssertionError('Unresolved margin deficit at execution quote.')
        old = spot
        spot = update_price(old, float(voluntary.sum()-forced.sum()), initial_holdings, cfg.price_impact)
        ret = float(np.log(spot/old))
        variance = update_variance(variance, ret, cfg.ewma_decay)
        sigma = annualized_volatility(variance, cfg.trading_days)
        prices.append(spot)
        record(t+1, old, ret, forced, voluntary, events, issued)
    premium, margin = mark_options(a, cfg, spot, sigma, cfg.steps)
    final = pd.DataFrame(dict(kind=a.kind, cash=a.cash, holdings=a.holdings, contracts=a.contracts,
                              strike=a.strike, expiry=a.expiry, defaulted=a.defaulted,
                              equity=a.cash+a.holdings*spot-a.contracts*premium, margin=margin))
    return SimulationResult(pd.DataFrame(rows), initial_holdings, int(seed), cfg, final)
