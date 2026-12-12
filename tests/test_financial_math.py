"""Numerical checks of the financial building blocks.
Implementation assisted by OpenAI ChatGPT (GPT-6.2).
"""
import numpy as np
import pytest
from src.option_pricing import put_price, call_price, put_payoff, put_greeks
from src.volatility import initial_daily_variance, update_variance, annualized_volatility, ewma_path
from src.margin import margin_per_put, required_margin, margin_deficit, forced_sale_units, portfolio_equity
from src.config import make_baseline, ExperimentConfig


def test_known_black_scholes_value():
    assert put_price(100, 100, 1, .05, .2) == pytest.approx(5.5735260223)
    assert call_price(100, 100, 1, .05, .2) == pytest.approx(10.4505835722)


def test_put_call_parity_and_bounds():
    s = np.array([60., 100., 140.]); k = 100; t = .25; r = .04; v = .25
    p = put_price(s, k, t, r, v); c = call_price(s, k, t, r, v)
    assert np.allclose(c - p, s - k * np.exp(-r*t))
    assert np.all(p >= np.maximum(k*np.exp(-r*t)-s, 0) - 1e-10)
    assert np.all(p <= k*np.exp(-r*t))


def test_expiry_and_zero_volatility():
    assert np.allclose(put_payoff([80,100,120],100), [20,0,0])
    assert put_price(80,100,.5,.04,0) == pytest.approx(100*np.exp(-.02)-80)
    assert put_price(100,100,0,.04,.2) == 0


def test_put_monotonicity():
    assert np.all(np.diff(put_price([80,100,120],100,.25,.04,.2)) < 0)
    assert np.all(np.diff(put_price(100,100,.25,.04,[.1,.2,.3])) > 0)


def test_greeks_finite_differences():
    s,k,t,r,v = 100,100,.25,.04,.2
    g = put_greeks(s,k,t,r,v); p = put_price(s,k,t,r,v)
    h = .01; eps = 1e-5
    up = put_price(s+h,k,t,r,v); down = put_price(s-h,k,t,r,v)
    assert g['delta'] == pytest.approx((up-down)/(2*h), abs=1e-6)
    assert g['gamma'] == pytest.approx((up-2*p+down)/h**2, abs=1e-6)
    assert g['vega'] == pytest.approx((put_price(s,k,t,r,v+eps)-put_price(s,k,t,r,v-eps))/(2*eps), abs=1e-6)
    assert g['theta'] == pytest.approx(-(put_price(s,k,t+eps,r,v)-put_price(s,k,t-eps,r,v))/(2*eps), abs=1e-6)
    assert g['rho'] == pytest.approx((put_price(s,k,t,r+eps,v)-put_price(s,k,t,r-eps,v))/(2*eps), abs=1e-6)


def test_ewma_update_and_annualization():
    initial = initial_daily_variance(.2)
    assert annualized_volatility(initial) == pytest.approx(.2)
    assert update_variance(initial,.05) == pytest.approx(.94*initial+.06*.05**2)
    path = ewma_path([.05,0,0],.2)
    assert len(path) == 4 and path[1] > path[0] and path[1] > path[2] > path[3]
    assert np.allclose(path[:2],ewma_path([.05],.2))


def test_margin_atm_and_otm_floor():
    assert margin_per_put(100,100,3,.15) == pytest.approx(18)
    assert margin_per_put(130,100,.1,.15) == pytest.approx(10.1)
    assert required_margin(100,100,3,2,.25) == pytest.approx(56)
    assert required_margin(100,100,3,0,.25) == 0


def test_margin_sale_and_equity_accounting():
    req = 56; cash = 30; spot = 100; holdings = 2; n = 2; premium = 3
    sale = forced_sale_units(cash,req,spot,holdings)
    assert sale == pytest.approx(.26)
    assert margin_deficit(cash+sale*spot,req) == pytest.approx(0)
    assert portfolio_equity(cash,holdings,spot,n,premium) == pytest.approx(portfolio_equity(cash+sale*spot,holdings-sale,spot,n,premium))
    assert forced_sale_units(cash,req,spot,.1) == pytest.approx(.1)
    assert forced_sale_units(60,req,spot,holdings) == 0


def test_vectorized_margin():
    assert np.allclose(required_margin(100,100,3,[0,1,2],.15),[0,18,36])
    assert np.allclose(forced_sale_units([30,60],[56,56],100,[2,2]),[.26,0])


def test_invalid_inputs():
    with pytest.raises(ValueError): put_price(0,100,.25,.04,.2)
    with pytest.raises(ValueError): put_greeks(100,100,0,.04,.2)
    with pytest.raises(ValueError): update_variance(.01,.01,1)
    with pytest.raises(ValueError): required_margin(100,100,3,-1)


def test_experiment_config():
    cfg = make_baseline(); exp = ExperimentConfig()
    assert cfg.n_agents == 200 and cfg.steps-cfg.burn_in == 1750
    assert cfg.margin_coefficient in exp.margin_levels and exp.replications == 50
    assert cfg.initial_annual_volatility > 0
