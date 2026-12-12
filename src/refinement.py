"""Separate calibration of the liquidity-buffer specification"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .config import ExperimentConfig, make_market_config, load_empirical_references
from .calibration import (GRID, SCREEN_RUNS, CONFIRM_RUNS, FINALISTS, VALIDATION_RUNS,
                          PILOT_RUNS, candidate_config, score_candidates, run_batch,
                          save_config, load_calibrated_config)

BUFFER = 0.05
NAMES = ('screen_runs', 'screen_ranking', 'confirmation_runs', 'confirmation_ranking',
         'validation_runs', 'margin_pilot_runs')


def refinement_seeds(stage, count):
    if stage not in (1, 2, 3, 4):
        raise ValueError('Unknown refinement stage.')
    return [int(s.generate_state(1, dtype=np.uint64)[0]) for s in
            np.random.SeedSequence([ExperimentConfig().calibration_seed, 55, stage]).spawn(count)]


def calibrate_buffer(n_jobs=1):
    refs = load_empirical_references()
    base = replace(make_market_config(refs), writer_cash_buffer_fraction=BUFFER)
    seeds = refinement_seeds(1, SCREEN_RUNS)
    screen = run_batch([(candidate_config(base, c), s, c) for c in range(len(GRID)) for s in seeds], n_jobs)
    ranking = score_candidates(screen, refs)
    finalists = ranking.candidate.iloc[:FINALISTS].tolist()
    seeds = refinement_seeds(2, CONFIRM_RUNS)
    confirm = run_batch([(candidate_config(base, c), s, c) for c in finalists for s in seeds], n_jobs)
    final = score_candidates(confirm, refs)
    cfg = candidate_config(base, int(final.candidate.iloc[0]))
    validation = run_batch([(cfg, s, -1) for s in refinement_seeds(3, VALIDATION_RUNS)], n_jobs)
    seeds = iter(refinement_seeds(4, len(ExperimentConfig().margin_levels)*PILOT_RUNS))
    pilot = run_batch([(replace(cfg, margin_coefficient=m), next(seeds), -1)
                       for m in ExperimentConfig().margin_levels for _ in range(PILOT_RUNS)], n_jobs)
    return cfg, (screen, ranking, confirm, final, validation, pilot)


def run_or_load(root, n_jobs=1, recompute=False):
    root = Path(root)
    tables = root / 'results' / 'tables'
    config = root / 'configs' / 'calibrated_market_buffer.json'
    manifest = config.with_name('refinement_manifest.json')
    paths = [tables / ('buffer_'+name+'.csv') for name in NAMES]
    inputs = sorted((root/'src').glob('*.py')) + [tables/'calibration_reference_values.csv', tables/'historical_statistics.csv']
    outputs = [config, *paths]
    def hashes():
        return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in inputs+outputs}
    valid = (manifest.exists() and all(p.exists() for p in outputs)
             and json.loads(manifest.read_text(encoding='utf-8')) == hashes())
    if valid and not recompute:
        return load_calibrated_config(config), tuple(pd.read_csv(p) for p in paths), True
    cfg, frames = calibrate_buffer(n_jobs)
    save_config(cfg, config)
    for path, frame in zip(paths, frames):
        frame.to_csv(path, index=False)
    manifest.write_text(json.dumps(hashes(), indent=2)+'\n', encoding='utf-8')
    return cfg, frames, False
