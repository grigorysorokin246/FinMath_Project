"""Integration and accounting checks; no hypothesis tests.
Implementation assisted by OpenAI ChatGPT (GPT-6.2).
"""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from src.config import make_market_config
from src.agents import initialize_agents, constrain_orders, desired_orders
from src.market import (Counterparty, execute_orders, update_price, issue_options,
                        mark_options, enforce_obligations)
from src.simulation import simulate
from src.metrics import expected_shortfall, maximum_drawdown, summarize_run


@pytest.fixture
def cfg():
    return make_market_config()


def test_population_and_initial_options(cfg):
    a = initialize_agents(cfg, np.random.default_rng(42)); cp = Counterparty()
    assert len(a.cash) == 200 and a.writers.sum() == 40
    initial_cash = a.cash.sum()
    n = issue_options(a, cp, cfg, 100, cfg.initial_annual_volatility, 0, a.writers, strict=True)
    assert n == 40 and a.contracts.sum() == 40
    _, req = mark_options(a, replace(cfg, margin_coefficient=.30), 100, cfg.initial_annual_volatility, 0)
    assert np.all(a.cash >= req)
    assert a.cash.sum()+cp.cash == pytest.approx(initial_cash)


def test_order_constraints_and_execution(cfg):
    a = initialize_agents(cfg, np.random.default_rng(1)); cp = Counterparty()
    cash, holdings = a.cash.sum(), a.holdings.sum()
    orders = constrain_orders(np.full(cfg.n_agents, 100.), a.cash, a.holdings, 100, 10)
    execute_orders(a, cp, orders, 100)
    assert np.allclose(a.cash, 10)
    assert a.cash.sum()+cp.cash == pytest.approx(cash)
    assert a.holdings.sum()+cp.holdings == pytest.approx(holdings)
    with pytest.raises(ValueError): execute_orders(a, cp, np.ones(cfg.n_agents), 100)


def test_strategy_direction(cfg):
    a = initialize_agents(cfg, np.random.default_rng(2))
    z = np.zeros(cfg.n_agents)
    order = desired_orders(a, cfg, 100, 110, 90, np.ones(cfg.n_agents), z, z)
    for kind in ['fundamentalist','momentum','noise']:
        assert (order[a.kind == kind] > 0).all()
    order = desired_orders(a, cfg, 100, 90, 110, -np.ones(cfg.n_agents), z, z)
    for kind in ['fundamentalist','momentum','noise']:
        assert (order[a.kind == kind] < 0).all()


def test_price_impact():
    assert update_price(100, 0, 400, .8) == 100
    assert update_price(100, -10, 400, .8) == pytest.approx(100*np.exp(-.02))
    assert update_price(100, 10, 400, .8) > 100


def test_actual_margin_sale(cfg):
    a = initialize_agents(cfg, np.random.default_rng(3)); cp = Counterparty()
    i = np.flatnonzero(a.writers)[0]
    a.cash[i] = 30; a.contracts[i] = 1; a.strike[i] = 100; a.expiry[i] = 21
    c = replace(cfg, margin_coefficient=.25)
    p, req = mark_options(a, c, 90, .163, 0)
    equity = a.cash[i]+a.holdings[i]*90-p[i]
    forced, closed, events = enforce_obligations(a, cp, c, 90, .163, 0)
    assert events['margin_calls'] == 1 and not closed[i]
    assert forced[i] == pytest.approx((req[i]-30)/90)
    assert a.cash[i] == pytest.approx(req[i])
    assert a.cash[i]+a.holdings[i]*90-p[i] == pytest.approx(equity)
    assert cp.cash == pytest.approx(-forced.sum()*90)


def test_expiry_settlement_and_default(cfg):
    a = initialize_agents(cfg, np.random.default_rng(4)); cp = Counterparty()
    i,j = np.flatnonzero(a.writers)[:2]
    a.cash[[i,j]] = [20,1]; a.holdings[[i,j]] = [2,.1]
    a.contracts[[i,j]] = 1; a.strike[[i,j]] = 100; a.expiry[[i,j]] = 1
    cash, units = a.cash.sum(), a.holdings.sum()
    forced, _, events = enforce_obligations(a, cp, cfg, 50, .163, 1)
    assert forced[i] == pytest.approx(.6) and forced[j] == pytest.approx(.1)
    assert events['expired_contracts'] == 2 and events['new_defaults'] == 1
    assert events['settlement_paid'] == pytest.approx(56)
    assert cp.unpaid_claims == pytest.approx(44)
    assert a.defaulted[j] and not a.defaulted[i] and a.contracts.sum() == 0
    assert a.cash.sum()+cp.cash == pytest.approx(cash)
    assert a.holdings.sum()+cp.holdings == pytest.approx(units)


def test_underfunded_position_closed(cfg):
    a = initialize_agents(cfg, np.random.default_rng(5)); cp = Counterparty()
    i = np.flatnonzero(a.writers)[0]
    a.cash[i] = 15; a.holdings[i] = .05; a.contracts[i] = 1; a.strike[i] = 100; a.expiry[i] = 21
    c = replace(cfg, margin_coefficient=.30)
    p, _ = mark_options(a, c, 90, .163, 0)
    forced, closed, events = enforce_obligations(a, cp, c, 90, .163, 0)
    assert closed[i] and a.contracts[i] == 0 and not a.defaulted[i]
    assert forced[i] == pytest.approx(.05)
    assert a.cash[i] == pytest.approx(15+4.5-p[i])
    assert events['closed_contracts'] == 1


def test_new_position_requires_cash(cfg):
    a = initialize_agents(cfg, np.random.default_rng(6)); cp = Counterparty()
    a.cash[a.writers] = 0
    assert issue_options(a, cp, cfg, 100, .163, 0, a.writers) == 0
    assert cp.cash == 0


def test_simulation_reproducibility_and_conservation(cfg):
    c = replace(cfg, steps=80, burn_in=10)
    a = simulate(c, 91); b = simulate(c, 91); d = simulate(c, 92)
    pd.testing.assert_frame_equal(a.path, b.path)
    assert not np.array_equal(a.path.price, d.path.price)
    assert len(a.path) == 81 and len(a.retained) == 70
    assert a.path.cash_error.abs().max() < 1e-6
    assert a.path.holdings_error.abs().max() < 1e-8
    assert (a.final_agents.cash >= -1e-9).all() and (a.final_agents.holdings >= -1e-9).all()
    assert np.allclose(a.path.log_return.iloc[1:], c.price_impact*a.path.net_order.iloc[1:]/a.initial_holdings)
    assert np.allclose(a.path.forced_sales, a.path.margin_sales+a.path.expiry_sales)
    assert a.path.active_contracts.max() <= c.put_writers
    assert a.path.expired_contracts.sum() > 0


def test_metrics_and_burn_in(cfg):
    assert expected_shortfall([-0.1,-0.05,0.01,0.02], .5) == pytest.approx(.075)
    assert maximum_drawdown([100,120,90,110]) == pytest.approx(.25)
    r = simulate(replace(cfg, steps=40, burn_in=10), 123)
    m = summarize_run(r)
    assert m['observations'] == 30
    assert m['maximum_drawdown'] == maximum_drawdown(r.path.price.iloc[10:])
    assert m['forced_liquidation_volume'] == pytest.approx(r.retained.forced_sales.sum()/r.initial_holdings)
