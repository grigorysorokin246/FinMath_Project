"""Calibration reproducibility and selection checks (ChatGPT-assisted)."""
from dataclasses import replace
import numpy as np
import pandas as pd
from src.calibration import (TARGETS, GRID, diagnostic_seeds, candidate_config,
                             score_candidates, save_config, load_calibrated_config)
from src.config import EmpiricalReferences, make_market_config


def test_stage_seeds():
    groups = [diagnostic_seeds(i, 20) for i in range(1, 5)]
    assert groups[0] == diagnostic_seeds(1, 20)
    assert len(set(sum(groups, []))) == 80


def test_candidate_and_loss():
    refs = EmpiricalReferences(.0005, .17, .36, .16, .005)
    base = make_market_config(refs)
    assert len(GRID) == 18
    assert all(candidate_config(base, i).margin_coefficient == .15 for i in range(len(GRID)))
    a = {k: getattr(refs, k) for k in TARGETS}
    b = dict(a, annualized_volatility=.23)
    runs = pd.DataFrame([dict(a, candidate=0), dict(b, candidate=1)])
    ranking = score_candidates(runs, refs)
    assert ranking.candidate.tolist() == [0, 1]
    assert np.isclose(ranking.loss.iloc[0], 0)


def test_config_roundtrip(tmp_path):
    refs = EmpiricalReferences(.0005, .17, .36, .16, .005)
    cfg = candidate_config(make_market_config(refs), 2)
    path = tmp_path / 'cfg.json'
    save_config(cfg, path)
    assert load_calibrated_config(path) == cfg
