"""Tests of final experimental and inference utilities. Source: OpenAI ChatGPT (GPT-6.2), 2026."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from src.experiments.runs import design, semantic_hash
from src.experiments.inference import welch, mann_whitney, omnibus, eta_squared, rng_for, permutation_rank, hypothesis_tests, buffer_contrasts
from src.calibration import diagnostic_seeds
from src.refinement import refinement_seeds

ROOT=Path(__file__).resolve().parents[1]


def test_design_and_seed_separation():
    main,sens=design(ROOT,'main'),design(ROOT,'sensitivity')
    assert len(main)==500 and len(sens)==240
    seeds={j[-1] for j in main+sens}
    assert len(seeds)==740
    prior=set(s for stage,n in [(1,3),(2,5),(3,12),(4,15)] for fn in (diagnostic_seeds,refinement_seeds) for s in fn(stage,n))
    assert seeds.isdisjoint(prior)
    assert all(j[1].steps==2000 and j[1].burn_in==250 and j[1].n_agents==200 for j in main+sens)
    assert all(j[1].writer_cash_buffer_fraction!=.05 for j in sens)


def test_semantic_hash_ignores_comments(tmp_path):
    p=tmp_path/'x.py'
    p.write_text('"""doc"""\nx=1\n')
    h=semantic_hash(p)
    p.write_text('# comment\nx = 1\n')
    assert h==semantic_hash(p)
    p.write_text('x=2\n')
    assert h!=semantic_hash(p)


def test_welch_matches_scipy():
    x=np.array([1.,2.,3.,5.,8.]); y=np.array([1.,1.,2.,3.,4.])
    r=welch(x,y)
    ref=stats.ttest_ind(x,y,equal_var=False,alternative='greater')
    assert np.isclose(r['statistic'],ref.statistic) and np.isclose(r['p_raw'],ref.pvalue)
    assert r['ci_low']<r['effect']<r['ci_high']
    assert welch(np.zeros(50),np.zeros(50))['p_raw']==1


def test_rank_effect_and_ties():
    r=mann_whitney(np.array([2.,2.,3.]),np.array([1.,2.,2.]),rng_for(1))
    assert np.isclose(r['effect'],7/9)
    assert 0<=r['ci_low']<=r['ci_high']<=1


def test_omnibus_degeneracy_and_eta():
    assert eta_squared([np.zeros(4),np.ones(4)])==1
    r=omnibus([np.zeros(5)]*5,rng_for(2))
    assert r['p_raw']==1 and r['effect']==0
    r=omnibus([np.zeros(5),np.arange(5.)],rng_for(3))
    assert np.isnan(r['p_raw']) and r['method']=='ANOVA unavailable'
    h,p=permutation_rank([np.zeros(5),np.arange(5.)],rng_for(4))
    assert h>0 and 0<p<=1


def test_holm_families_and_sensitivity():
    rng=np.random.default_rng(42)
    rows=[]
    for model in ('A','B'):
        for margin in (.10,.15,.20,.25,.30):
            for i in range(50):
                rows.append(dict(model=model,margin_coefficient=margin,buffer_fraction=.05 if model=='B' else np.nan,
                                 expected_shortfall_95=rng.normal(margin,.1),maximum_drawdown=rng.uniform(0,1),
                                 forced_liquidation_volume=0. if model=='A' else rng.uniform(0,margin)))
    frame=pd.DataFrame(rows)
    tests,extra=hypothesis_tests(frame)
    assert len(tests)==8 and len(extra)==2
    assert (tests.p_holm>=tests.p_raw.fillna(1.)-1e-12).all()
    assert (tests.loc[(tests.model=='A')&tests.hypothesis.str.startswith('H3'),'p_raw']==1).all()
    assert len(buffer_contrasts(frame[frame.model=='B']))==3
