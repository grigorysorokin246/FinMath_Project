"""Simulation design, execution and cache validation."""
import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from ..config import ExperimentConfig
from ..calibration import load_calibrated_config
from ..simulation import simulate
from ..metrics import summarize_run

E = ExperimentConfig()
BUFFERS = (0.025, 0.05, 0.10, 0.15, 0.20)
SENS_MARGINS = (0.15, 0.25)
SENS_REPS = 30
METRICS = ('expected_shortfall_95', 'maximum_drawdown', 'forced_liquidation_volume')


def design(root, stage):
    root = Path(root)
    a = load_calibrated_config(root/'configs/calibrated_market.json')
    b = load_calibrated_config(root/'configs/calibrated_market_buffer.json')
    if a.writer_cash_buffer_fraction is not None or b.writer_cash_buffer_fraction != 0.05:
        raise ValueError('Unexpected frozen configurations.')
    if stage == 'main':
        groups = [(model, replace(cfg, margin_coefficient=m), E.replications)
                  for model, cfg in [('A', a), ('B', b)] for m in E.margin_levels]
        stage_id = 1
    elif stage == 'sensitivity':
        groups = [('B', replace(b, margin_coefficient=m, writer_cash_buffer_fraction=buffer), SENS_REPS)
                  for buffer in BUFFERS if buffer != 0.05 for m in SENS_MARGINS]
        stage_id = 2
    else:
        raise ValueError(stage)
    seeds = iter(np.random.SeedSequence([E.experiment_seed, stage_id]).spawn(sum(n for _, _, n in groups)))
    jobs = [(model, cfg, rep, int(next(seeds).generate_state(1, dtype=np.uint64)[0]) & ((1<<63)-1))
            for model, cfg, n in groups for rep in range(1, n+1)]
    if len({s for _, _, _, s in jobs}) != len(jobs):
        raise ValueError('Duplicate seeds.')
    return jobs


def one_run(model, cfg, rep, seed):
    result = simulate(cfg, seed)
    p = result.retained
    row = summarize_run(result, E.es_tail_probability)
    row.update(model=model, replication=rep, buffer_fraction=cfg.writer_cash_buffer_fraction,
               margin_call_days=int((p.margin_calls > 0).sum()), expired_contracts=int(p.expired_contracts.sum()),
               max_cash_error=float(result.path.cash_error.abs().max()),
               max_holdings_error=float(result.path.holdings_error.abs().max()),
               initial_holdings=result.initial_holdings)
    return row, result.path if rep == 1 else None


def semantic_hash(path):
    path = Path(path)
    if path.suffix == '.py':
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    node.body = node.body[1:]
        data = ast.dump(tree, include_attributes=False).encode()
    elif path.suffix == '.json':
        data = json.dumps(json.loads(path.read_text(encoding='utf-8-sig')), sort_keys=True).encode()
    else:
        data = path.read_bytes()
    return hashlib.sha256(data).hexdigest()


def inputs(root):
    root = Path(root)
    paths = [root/'src'/f'{name}.py' for name in ('config','agents','market','margin','option_pricing','volatility','simulation','metrics','calibration')]
    paths += [root/'src/experiments/runs.py', root/'configs/calibrated_market.json', root/'configs/calibrated_market_buffer.json']
    return {p.relative_to(root).as_posix(): semantic_hash(p) for p in paths}


def check_runs(frame, jobs):
    expected = {(model, cfg.margin_coefficient, cfg.writer_cash_buffer_fraction or 0., rep, seed)
                for model, cfg, rep, seed in jobs}
    actual = set(zip(frame.model, frame.margin_coefficient, frame.buffer_fraction.fillna(0.), frame.replication, frame.seed))
    if len(frame) != len(jobs) or actual != expected or frame.seed.duplicated().any():
        raise ValueError('Run design mismatch.')
    if not np.isfinite(frame[list(METRICS)].to_numpy()).all() or not (frame.observations == 1750).all():
        raise ValueError('Invalid run metrics.')
    if (frame.max_cash_error > 1e-5).any() or (frame.max_holdings_error > 1e-6).any():
        raise ValueError('Conservation error.')
    if not np.allclose(frame.forced_sales_units, frame.margin_sales_units+frame.expiry_sales_units):
        raise ValueError('Forced sales accounting mismatch.')


def run_or_load(root, stage, n_jobs=4, recompute=False):
    root = Path(root)
    tables = root/'results/tables'
    tables.mkdir(parents=True, exist_ok=True)
    path = tables/f'{stage}_experiment_runs.csv'
    manifest = root/'configs'/f'{stage}_experiment_manifest.json'
    samples = root/'results/simulations'
    samples.mkdir(parents=True, exist_ok=True)
    jobs = design(root, stage)
    signature = inputs(root)
    if not recompute and path.exists() and manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        if meta['inputs'] == signature and meta['output'] == semantic_hash(path):
            frame = pd.read_csv(path, dtype={'seed': 'int64'})
            check_runs(frame, jobs)
            return frame, True
    rows = []
    stream = Parallel(n_jobs=n_jobs, return_as='generator', batch_size=1)(delayed(one_run)(*job) for job in jobs)
    for i, (row, daily) in enumerate(stream, 1):
        rows.append(row)
        if daily is not None:
            tag = f"{stage}_{row['model']}_m{row['margin_coefficient']:.3f}_b{row['buffer_fraction'] or 0:.3f}"
            daily.to_csv(samples/f'{tag}.csv.gz', index=False, compression='gzip')
        if i % 25 == 0 or i == len(jobs):
            print(f'{stage}: {i}/{len(jobs)}', flush=True)
    frame = pd.DataFrame(rows)
    check_runs(frame, jobs)
    frame.to_csv(path, index=False)
    manifest.write_text(json.dumps({'inputs': signature, 'output': semantic_hash(path)}, indent=2)+'\n', encoding='utf-8')
    return frame, False
