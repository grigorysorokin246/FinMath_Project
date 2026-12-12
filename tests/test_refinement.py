"""Liquidity-buffer strategy and backward-compatibility checks (ChatGPT-assisted)."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from src.config import make_market_config
from src.agents import initialize_agents, desired_orders
from src.market import Counterparty, execute_orders, mark_options, enforce_obligations
from src.simulation import simulate, validate_config
from src.calibration import diagnostic_seeds, load_calibrated_config
from src.refinement import refinement_seeds


def test_buffer_target_and_direction():
    cfg = replace(make_market_config(), writer_cash_buffer_fraction=.05)
    a = initialize_agents(cfg, np.random.default_rng(42))
    i,j,k = np.flatnonzero(a.writers)[:3]
    a.contracts[[i,j,k]] = 1
    a.cash[[i,j,k]] = [30, 21, 25]
    margin = np.zeros(cfg.n_agents); margin[[i,j,k]] = 20
    z = np.zeros(cfg.n_agents)
    q = desired_orders(a,cfg,100,100,100,z,margin,z)
    assert q[i] == pytest.approx(.0025)
    assert q[j] == pytest.approx(-.002)
    assert q[k] == pytest.approx(0)
    assert (a.cash-q*100 >= margin-1e-9).all()
    larger = replace(cfg, writer_cash_buffer_fraction=.10)
    q2 = desired_orders(a,larger,100,100,100,z,margin,z)
    assert q2[i] == pytest.approx(0)
    assert q2[j] < q[j]


def test_flat_writer_renewal_reserve():
    cfg = replace(make_market_config(), writer_cash_buffer_fraction=.05,
                  margin_coefficient=.25)
    a = initialize_agents(cfg, np.random.default_rng(43))
    i,j = np.flatnonzero(a.writers)[:2]
    a.cash[[i,j]] = [20, 40]
    z = np.zeros(cfg.n_agents)
    q = desired_orders(a,cfg,100,100,100,z,z,z)
    assert q[i] < 0 and q[j] > 0
    assert a.cash[j]-q[j]*100 >= 25
    assert not z.any()


def test_buffer_sales_are_voluntary_until_margin_breach():
    cfg = replace(make_market_config(), writer_cash_buffer_fraction=.05)
    a = initialize_agents(cfg, np.random.default_rng(44)); cp = Counterparty()
    i = np.flatnonzero(a.writers)[0]
    a.contracts[i] = 1; a.strike[i] = 100; a.expiry[i] = 21
    premium, margin = mark_options(a,cfg,100,.163,0)
    a.cash[i] = margin[i]+1
    forced, _, events = enforce_obligations(a,cp,cfg,100,.163,0)
    assert events['margin_calls'] == 0 and forced.sum() == 0
    q = desired_orders(a,cfg,100,100,100,np.zeros(cfg.n_agents),margin,premium)
    assert q[i] < 0
    execute_orders(a,cp,q,100)
    forced, _, events = enforce_obligations(a,cp,cfg,80,.163,1)
    assert events['margin_calls'] == 1 and forced[i] > 0


def test_buffer_config_and_old_json(tmp_path):
    cfg = make_market_config()
    assert cfg.writer_cash_buffer_fraction is None
    import json
    from dataclasses import asdict
    data = asdict(cfg); del data['writer_cash_buffer_fraction']
    p = tmp_path/'old.json'; p.write_text(json.dumps(data))
    assert load_calibrated_config(p) == cfg
    for bad in (-.01, 1.01, float('nan')):
        with pytest.raises(ValueError):
            validate_config(replace(cfg, writer_cash_buffer_fraction=bad))


def test_buffer_simulation_conservation_and_reproducibility():
    cfg = replace(make_market_config(), writer_cash_buffer_fraction=.05, steps=100, burn_in=10)
    a = simulate(cfg,1234); b = simulate(cfg,1234)
    pd.testing.assert_frame_equal(a.path,b.path)
    assert a.path.cash_error.abs().max() < 1e-6
    assert a.path.holdings_error.abs().max() < 1e-8
    assert a.path.active_contracts.max() <= cfg.put_writers
    assert np.allclose(a.path.forced_sales,a.path.margin_sales+a.path.expiry_sales)
    assert a.path.expired_contracts.sum() > 0


def test_refinement_seeds_disjoint():
    old = set(sum([diagnostic_seeds(i,20) for i in range(1,5)],[]))
    new = sum([refinement_seeds(i,20) for i in range(1,5)],[])
    assert len(set(new)) == 80 and not old.intersection(new)
    assert refinement_seeds(1,20) == refinement_seeds(1,20)
