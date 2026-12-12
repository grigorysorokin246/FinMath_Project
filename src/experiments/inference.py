"""Run-level inference and sensitivity estimates."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from ..config import ExperimentConfig
from .runs import METRICS

E = ExperimentConfig()
B = E.bootstrap_replications


def rng_for(*keys):
    return np.random.default_rng(np.random.SeedSequence([E.bootstrap_seed, *keys]))


def interval(values):
    return tuple(np.quantile(values, [0.025, 0.975]))


def resample(x, rng):
    return rng.choice(x, size=(B, len(x)), replace=True)


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    delta = x.mean()-y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    a, b = vx/len(x), vy/len(y)
    if a+b == 0:
        return dict(statistic=np.nan, p_raw=1. if delta == 0 else np.nan, effect=delta,
                    ci_low=delta, ci_high=delta, hedges_g=np.nan,
                    df=np.nan, note='Both samples constant; empirical interval is degenerate; no population inference.')
    df = (a+b)**2/(a*a/(len(x)-1)+b*b/(len(y)-1))
    se = np.sqrt(a+b)
    t = delta/se
    q = stats.t.ppf(.975, df)*se
    pooled = np.sqrt(((len(x)-1)*vx+(len(y)-1)*vy)/(len(x)+len(y)-2))
    g = (1-3/(4*(len(x)+len(y))-9))*delta/pooled
    return dict(statistic=t, p_raw=stats.t.sf(t,df), effect=delta, ci_low=delta-q, ci_high=delta+q,
                hedges_g=g, df=df, note='Welch interval; mean difference (25% minus 15%).')


def superiority(x,y):
    return np.mean(x[..., :, None] > y[..., None, :], axis=(-2,-1)) + .5*np.mean(x[..., :, None] == y[..., None, :], axis=(-2,-1))


def mann_whitney(x,y,rng):
    x,y = np.asarray(x,float), np.asarray(y,float)
    u,p = stats.mannwhitneyu(x,y,alternative='greater',method='asymptotic')
    xb,yb = resample(x,rng),resample(y,rng)
    lo,hi = interval(superiority(xb,yb))
    return dict(statistic=u,p_raw=p,effect=u/(len(x)*len(y)),ci_low=lo,ci_high=hi,
                note='Probability of superiority with half weight for ties; rank/distribution comparison.')


def eta_squared(groups):
    groups = [np.asarray(g,float) for g in groups]
    all_values = np.concatenate(groups,axis=-1)
    grand = all_values.mean(axis=-1,keepdims=True)
    ss_total = np.sum((all_values-grand)**2,axis=-1)
    ss_between = sum(g.shape[-1]*(g.mean(axis=-1)-grand[...,0])**2 for g in groups)
    return np.divide(ss_between,ss_total,out=np.zeros_like(ss_total,dtype=float),where=ss_total>0)


def omnibus(groups,rng):
    groups = [np.asarray(g,float) for g in groups]
    effect = float(eta_squared(groups))
    lo,hi = interval(eta_squared([resample(g,rng) for g in groups]))
    result = dict(effect=effect,ci_low=lo,ci_high=hi,statistic=np.nan,p_raw=np.nan,
                  levene_p=np.nan,nominal_anova_p=np.nan,nominal_anova_F=np.nan,method='One-way ANOVA',note='')
    if np.ptp(np.concatenate(groups)) == 0:
        result.update(p_raw=1.,note='All observations identical; p=1 by convention, eta-squared=0 by convention; no population inference.')
        return result
    variances = np.array([g.var(ddof=1) for g in groups])
    lev = stats.levene(*groups,center='median').pvalue
    f,p = stats.f_oneway(*groups)
    result.update(levene_p=lev,nominal_anova_p=p,nominal_anova_F=f)
    if np.any(variances == 0):
        result.update(method='ANOVA unavailable',note='At least one group has zero variance; Welch ANOVA is undefined. Classical ANOVA is nominal only; p=1 used for Holm bookkeeping, not as an observed p-value.')
    elif not np.isfinite(lev) or lev < E.alpha:
        w = anova_oneway(groups,use_var='unequal')
        result.update(method='Welch ANOVA',statistic=w.statistic,p_raw=w.pvalue,
                      note='Unequal variances; eta-squared is descriptive. Approximate inference under skewness.')
    else:
        result.update(statistic=f,p_raw=p,note='Classical ANOVA; eta-squared is descriptive. Approximate inference under skewness.')
    return result


def permutation_rank(groups,rng):
    lengths = [len(g) for g in groups]
    pooled = np.concatenate(groups)
    if np.ptp(pooled) == 0:
        return np.nan,1.
    ranks = stats.rankdata(pooled)
    n = len(ranks)
    correction = stats.tiecorrect(ranks)
    boundaries = np.cumsum([0]+lengths)
    def statistic(r):
        return (12/(n*(n+1))*sum(r[boundaries[i]:boundaries[i+1]].sum()**2/size for i,size in enumerate(lengths))-3*(n+1))/correction
    observed = statistic(ranks)
    exceed = sum(statistic(rng.permutation(ranks)) >= observed-1e-12 for _ in range(B))
    return observed,(exceed+1)/(B+1)


def diagnostics(frame):
    rows = []
    for (model,margin),group in frame.groupby(['model','margin_coefficient']):
        for metric in METRICS:
            x = group[metric].to_numpy()
            constant = np.ptp(x)==0
            rows.append(dict(model=model,margin_coefficient=margin,metric=metric,n=len(x),mean=x.mean(),
                             sd=x.std(ddof=1),zero_share=np.mean(x==0),constant=constant,
                             shapiro_p=np.nan if constant else stats.shapiro(x).pvalue,
                             skewness=np.nan if constant else stats.skew(x,bias=False)))
    return pd.DataFrame(rows)


def hypothesis_tests(frame):
    rows,extra = [],[]
    for mid,model in enumerate(('A','B'),1):
        sub = frame[frame.model==model]
        def group(metric,margin):
            return sub.loc[sub.margin_coefficient==margin,metric].to_numpy()
        x,y = group(METRICS[0],.25),group(METRICS[0],.15)
        rows.append(dict(model=model,hypothesis='H1',metric=METRICS[0],method='Welch t (greater)',
                         effect_name='Mean difference',n25=len(x),n15=len(y),n_total=len(x)+len(y),**welch(x,y)))
        x,y = group(METRICS[1],.25),group(METRICS[1],.15)
        rows.append(dict(model=model,hypothesis='H2',metric=METRICS[1],method='Mann–Whitney U (greater)',
                         effect_name='Probability of superiority',n25=len(x),n15=len(y),n_total=len(x)+len(y),**mann_whitney(x,y,rng_for(mid,2))))
        groups = [group(METRICS[2],m) for m in E.margin_levels]
        rows.append(dict(model=model,hypothesis='H3',metric=METRICS[2],effect_name='Eta-squared',
                         n25=len(groups[3]),n15=len(groups[1]),n_total=sum(map(len,groups)),**omnibus(groups,rng_for(mid,3))))
        x,y = groups[3],groups[1]
        rows.append(dict(model=model,hypothesis='H3 contrast',metric=METRICS[2],method='Welch t (greater)',
                         effect_name='Mean difference',n25=len(x),n15=len(y),n_total=len(x)+len(y),**welch(x,y)))
        h,p = permutation_rank(groups,rng_for(mid,4))
        extra.append(dict(model=model,method='Permutation Kruskal–Wallis',statistic=h,p_raw=p,
                          effect_name='Descriptive eta-squared (original scale)',effect=float(eta_squared(groups)),
                          ci_low=rows[-2]['ci_low'],ci_high=rows[-2]['ci_high'],
                          null='Identical FLV distributions; not equality of means alone.'))
    tests = pd.DataFrame(rows)
    tests['p_holm'] = np.nan
    for model,idx in tests.groupby('model').groups.items():
        p = tests.loc[idx,'p_raw'].fillna(1.)
        tests.loc[idx,'p_holm'] = multipletests(p,alpha=E.alpha,method='holm')[1]
    tests['decision'] = np.where(tests.p_raw.isna(),'Not testable',np.where(tests.p_holm<E.alpha,'Reject H0','Do not reject H0'))
    tests['family'] = tests.model.map({'A':'Primary','B':'Exploratory'})
    supplemental = pd.DataFrame(extra)
    supplemental['p_holm'] = multipletests(supplemental.p_raw,method='holm')[1]
    return tests,supplemental


def group_summary(frame, keys, metrics, seed_stage):
    rows = []
    for i,(values,group) in enumerate(frame.groupby(keys,dropna=False,sort=True)):
        values = values if isinstance(values,tuple) else (values,)
        for j,metric in enumerate(metrics):
            x = group[metric].to_numpy(float)
            lo,hi = interval(resample(x,rng_for(seed_stage,i,j)).mean(axis=1))
            rows.append(dict(zip(keys,values)) | dict(metric=metric,n=len(x),mean=x.mean(),sd=x.std(ddof=1),
                                                       median=np.median(x),ci_low=lo,ci_high=hi,zero_share=np.mean(x==0)))
    return pd.DataFrame(rows)


def buffer_contrasts(frame):
    rows=[]
    for i,(buffer,sub) in enumerate(frame.groupby('buffer_fraction')):
        for j,metric in enumerate(METRICS):
            x=sub.loc[sub.margin_coefficient==.25,metric].to_numpy()
            y=sub.loc[sub.margin_coefficient==.15,metric].to_numpy()
            rng=rng_for(90,i,j)
            lo,hi=interval(resample(x,rng).mean(axis=1)-resample(y,rng).mean(axis=1))
            rows.append(dict(buffer_fraction=buffer,metric=metric,n25=len(x),n15=len(y),
                             difference=x.mean()-y.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)
