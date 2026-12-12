"""Moment matching and independent diagnostic simulations.
"""
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .config import ExperimentConfig, MarketConfig, make_market_config, load_empirical_references
from .simulation import simulate
from .metrics import summarize_run

TARGETS = ('mean_daily_log_return', 'annualized_volatility', 'absolute_return_acf_1')
SCALES = np.array([0.0005, 0.03, 0.10])
PARAMETERS = ('fundamental_daily_volatility', 'momentum_strength', 'noise_strength')
GRID = tuple(product((0.012, 0.018), (0.65, 1.30, 2.00), (0.18, 0.27, 0.35)))
SCREEN_RUNS, CONFIRM_RUNS, FINALISTS, VALIDATION_RUNS, PILOT_RUNS = 3, 5, 3, 12, 3


def diagnostic_seeds(stage, count):
    """Independent stage streams; common random numbers within calibration stage."""
    if stage not in (1, 2, 3, 4):
        raise ValueError('Unknown diagnostic stage.')
    return [int(s.generate_state(1, dtype=np.uint64)[0]) for s in
            np.random.SeedSequence([ExperimentConfig().calibration_seed, stage]).spawn(count)]


def _run(cfg, seed, candidate):
    result = simulate(cfg, seed)
    row = summarize_run(result)
    row.update(candidate=candidate, expired_contracts=int(result.retained.expired_contracts.sum()),
               max_cash_error=float(result.path.cash_error.abs().max()),
               max_holdings_error=float(result.path.holdings_error.abs().max()))
    return row


def run_batch(jobs, n_jobs=1):
    rows = Parallel(n_jobs=n_jobs)(delayed(_run)(cfg, seed, cid) for cfg, seed, cid in jobs)
    df = pd.DataFrame(rows)
    if not np.isfinite(df[list(TARGETS)].to_numpy()).all():
        raise ValueError('Non-finite calibration moments.')
    return df


def candidate_config(base, candidate):
    return replace(base, **dict(zip(PARAMETERS, GRID[int(candidate)])))


def score_candidates(runs, refs):
    target = np.array([getattr(refs, k) for k in TARGETS])
    means = runs.groupby('candidate')[list(TARGETS)].mean()
    means['loss'] = np.mean(((means[list(TARGETS)].to_numpy()-target)/SCALES)**2, axis=1)
    for i, key in enumerate(PARAMETERS):
        means[key] = [GRID[int(c)][i] for c in means.index]
    return means.reset_index().sort_values(['loss','candidate']).reset_index(drop=True)


def calibrate(n_jobs=1):
    refs = load_empirical_references()
    base = make_market_config(refs)
    seeds = diagnostic_seeds(1, SCREEN_RUNS)
    screen = run_batch([(candidate_config(base, c), s, c) for c in range(len(GRID)) for s in seeds], n_jobs)
    ranking = score_candidates(screen, refs)
    finalists = ranking.candidate.iloc[:FINALISTS].tolist()
    seeds = diagnostic_seeds(2, CONFIRM_RUNS)
    confirm = run_batch([(candidate_config(base, c), s, c) for c in finalists for s in seeds], n_jobs)
    final_ranking = score_candidates(confirm, refs)
    winner = int(final_ranking.candidate.iloc[0])
    return candidate_config(base, winner), screen, ranking, confirm, final_ranking


def validate(cfg, n_jobs=1):
    return run_batch([(cfg, s, -1) for s in diagnostic_seeds(3, VALIDATION_RUNS)], n_jobs)


def margin_pilot(cfg, n_jobs=1):
    levels = ExperimentConfig().margin_levels
    seeds = iter(diagnostic_seeds(4, len(levels)*PILOT_RUNS))
    return run_batch([(replace(cfg, margin_coefficient=m), next(seeds), -1)
                      for m in levels for _ in range(PILOT_RUNS)], n_jobs)


def save_config(cfg, path):
    Path(path).write_text(json.dumps(asdict(cfg), indent=2)+'\n', encoding='utf-8')


def load_calibrated_config(path):
    return MarketConfig(**json.loads(Path(path).read_text(encoding='utf-8')))
