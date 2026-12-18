"""Recompute the paper statistics from the archived evaluation logs."""
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ID, D, MARKETS, NUM, BOOT, metrics, summary, effect, curves

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
REF = ROOT / 'reference'
T = ROOT / 'reproduced'
ARCHIVE = True
M='adaptive_kl'
CASES=['reset','hidden','full','fixed','inverse','adaptive','reset_kl','pilot_kl','oldpilot_kl','inverse_kl',M]

def stage_data(folder, methods):
    raw = pd.read_csv(DATA / (folder + '.csv'))
    assert set(raw.market) == set(MARKETS)
    frames = []
    for m in MARKETS:
        frame = raw.loc[raw.market == m].copy()
        assert set(frame.market)=={m} and len(frame)==NUM[m]*100 and set(frame.method)==set(methods)
        assert not frame.duplicated(ID+['method','steps']).any()
        assert np.isfinite(frame.select_dtypes('number').values).all()
        assert frame[frame.stage==1].penalty.eq(0).all() and frame[frame.stage>1].penalty.max()>0
        frame.loc[frame.stage==NUM[m],frame.columns.str.startswith('next_')]=np.nan
        frames.append(frame[frame.stage>1])
    return pd.concat(frames,ignore_index=True)
def save(df,stem,idx=False):
    df.to_csv(T/(stem+'.csv'),index=idx,float_format='%.12g')
def audit():
    old=pd.read_csv(DATA/'all_steps.csv')
    old=old[old.stage>1].copy()
    paired=pd.read_csv(DATA/'paired_steps.csv')
    assert len(old)==62400 and len(paired)==20800
    save(curves(paired), 'budgets')
    target=old[(old.steps==10000)&(old.method=='reset')].set_index(ID).mc_mse
    old=old[old.method!='adaptive']
    tables=[metrics(old,target)]
    frames=[paired]
    frames+=[stage_data('supplement',['reset_kl','pilot_kl']),stage_data('prior',['oldpilot_kl','inverse_kl'])]
    for frame in frames:
        assert len(frame)==20800
        assert frame.groupby(ID).alarm.first().equals(old.groupby(ID).alarm.first())
    new=pd.concat(frames,ignore_index=True)
    assert new.loc[new.steps==10000].groupby('method').next_reward.count().eq(2040).all()
    assert not new.duplicated(ID + ['method','steps']).any()
    assert set(new.seed) == set(range(10))
    tables.append(metrics(new,target))
    t=pd.concat(tables)
    g=summary(t)
    g=g.reindex([m for m in CASES if m in g.index])
    save(t,'by_seed',True)
    save(g,'all_methods',True)
    def vs(t,m):
        return [effect(t,k,m) for k in ['mc_mse','by5','miss','grad_var','clip','return5000','return10000','return20000','next_return','adv_var','next_mc_mse']+
           (['end_kl','end_kl_p95','above'] if m=='adaptive' or m.endswith('_kl') else [])]
    contrast=pd.DataFrame([x for m in g.index if m!=M for x in vs(t,m)])
    save(contrast,'estimates')
    bymarket=[]
    for m in MARKETS:
        z=t.loc[t.index.get_level_values('market')==m]
        for comp in ['adaptive','inverse_kl','oldpilot_kl','pilot_kl','reset_kl']:
            if comp in g.index:bymarket.extend(dict(market=m,**r) for r in vs(z,comp))
    save(pd.DataFrame(bymarket),'by_market')
    curve=[]
    for m,d in pd.concat([old,new],ignore_index=True).groupby('method'):
        for k,d0 in d.groupby('steps'):
            other=d0.assign(value=np.log(d0.mc_mse)).groupby(['market','seed']).value.mean().groupby('seed').mean().to_numpy()
            assert len(other)==10
            lo,hi=np.exp(np.quantile(other[BOOT].mean(1),[.025,.975]))
            curve.append(dict(method=m,steps=k,err=np.exp(other.mean()),low=lo,high=hi))
    save(pd.DataFrame(curve),'curve')
    q=paired[paired.method==M].copy()
    q['exceed']=q.end_kl>.008
    h=q[q.steps==10000].copy()
    A,B,C,w=h.old,h.fresh,h.cross,h.alpha
    H=A+B-2*C
    b=B/(A+B)
    h['boundary']=w.isin([0.,1.])
    h['disagreement']=H
    h['inverse']=b
    h['shift']=(b-w).abs()
    h['gap']=H*(b-w)**2+2*(H*w-(B-C))*(b-w)
    h['fraction_gap']=h.gap/(B+2*(C-B)*b+H*b*b)
    assert H.min()>1e-12 and h.gap.min()>-1e-9
    np.testing.assert_allclose(((B-C)/H).clip(0,1),w,atol=1e-4)
    h['interior']=(w>0)&(w<1)
    ag=h.groupby('market')[['alpha','boundary','nfit','ncal','inverse','shift','gap','fraction_gap','days','mass','accepted']].mean()
    ag['exceed']=q.groupby('market').exceed.mean()
    ag.loc['equal_panel']=ag.mean()
    save(ag,'weights',True)
    save(h[ID+['alarm','alpha','boundary','inverse','shift','gap','fraction_gap','disagreement']],'calibration')

    # Leave one history out. Deleting one panel is a sensitivity check, not a new confidence interval.
    loo=[]
    for m in MARKETS:
        g0=t.loc[t.index.get_level_values('market')!=m]
        loo.extend(dict(omitted=m,**z) for z in vs(g0,'adaptive'))
    save(pd.DataFrame(loo),'leave_one_panel_out')

    reset10 = t.xs('reset', level='method').logerr10000
    rows = []
    for name in CASES:
        block = t.xs(name, level='method')
        assert len(block) == 40
        delta = (block.logerr5000 - reset10).groupby(level='seed').mean()
        ratio, low, high = interval(delta, geometric=True)
        rows.append(dict(method=name, R5_10=ratio, low=low, high=high,
                         Hit5_pct=100*block.by5.mean(), E=g.loc[name, 'mc_mse'],
                         Next_bp=block.next_return.mean()))
    report = pd.DataFrame(rows)
    save(report, 'overview')
    print(report.round(5).to_string(index=False))
    if not ARCHIVE:
        return
    expected = pd.read_csv(REF/'historical.csv')
    for row in expected[expected.market=='all'].itertuples():
        v = report.set_index('method').loc[row.method]
        np.testing.assert_allclose([v.R5_10,v.low,v.high,v.Hit5_pct],
            [row.logR_mean,row.logR_lo,row.logR_hi,row.hit_mean],rtol=1e-7)


def interval(x, geometric=False):
    x = np.asarray(x)
    assert x.shape == (10,) and np.isfinite(x).all()
    bounds = np.quantile(x[BOOT].mean(axis=1), [.025,.975])
    values = np.r_[x.mean(), bounds]
    return np.exp(values) if geometric else values


def accounts():
    p = pd.read_csv(DATA/'accounts.csv')
    assert len(p)==120 and not p.duplicated(['market','method','seed']).any()
    assert set(p.market)==set(MARKETS)
    deltas = []
    measures = ['CR','SR','MDD','turnover_pct','fee_bp','daily_log_bp','gross_CR','fee_log_bp']
    for key in measures:
        tab = p.pivot(index=['market','seed'],columns='method',values=key)
        for control in ['reset','adaptive']:
            q = tab[M] - tab[control]
            for market in ['all',*MARKETS]:
                x = q.groupby('seed').mean() if market=='all' else q.loc[market]
                deltas.append([market,control,key,*interval(x)])
    save(pd.DataFrame(deltas,columns='market control metric ACT_minus_control lo hi'.split()),'trading_pairs')


def common_targets():
    q = pd.read_csv(DATA/'same_target.csv')
    assert len(q)==2080 and not q.duplicated(ID).any()
    rows = []
    for market in ['all',*MARKETS]:
        v = q if market=='all' else q[q.market==market]
        def block(values):
            return values.groupby([v.market,v.seed]).mean().groupby('seed').mean()
        for name in ['fresh','carried','equal','inverse','mixed']:
            base = np.exp(block(np.log(v[name])).mean())
            ratio = interval(block(np.log(v.mixed/v[name])), geometric=True)
            wins = block(100.*(v.mixed<v[name])).mean()
            rows.append([market,name,len(v),base,*ratio,wins])
    save(pd.DataFrame(rows,columns='market control N MSE ratio lo hi strict_win_pct'.split()),'common')


def probes():
    data = pd.read_csv(DATA/'probes.csv')
    assert len(data)==1425 and not data.duplicated(ID+['steps','method']).any()
    expected=pd.read_csv(DATA/'native_all.csv')
    ix=ID+['steps','method']
    y=data[data.method.isin(['adaptive',M])].set_index(ix).sort_index()
    assert len(y)==570 and y.archived_error.max()<1e-7
    for k in ['kl','clip','end_kl','alpha','adv_var','vloss','forward_bp']:
        np.testing.assert_allclose(y[k],expected.set_index(ix).sort_index()[k],atol=1e-6 if k=='forward_bp' else 1e-7,rtol=0)
    data['bound']=data.maxsd*np.sqrt(data.probe_kl)/2
    assert (data.probe_tv<=data.bound+1e-6).all()
    x=data[data.steps==10000].copy()
    assert list(x.groupby('market').size().sort_values())==[45,45,45,150]
    assert x.groupby(ID).nprobe.nunique().eq(1).all()
    cols=['end_kl','probe_kl','probe_tv','bound','forward_bp','vloss','clip','nprobe','cpu_s']
    u=x.groupby(['market','method'])[cols].mean()
    v=u.groupby('method').mean().loc[['adaptive','loose',M,'tight','inverse_kl']]
    for k in ['probe_tv','probe_kl','end_kl','vloss']:
        v[k+'_ratio']=v[k]/v.loc['adaptive',k]
    pairs=x.pivot(index=ID,columns='method',values='probe_tv')
    v['smaller']=(pairs.lt(pairs.adaptive-1e-9,axis=0)).sum()
    v['larger']=(pairs.gt(pairs.adaptive+1e-9,axis=0)).sum()
    save(u,'probe_panels',True)
    save(v,'probe_summary',True)

def verify():
    names = ['all_methods','estimates','by_market','curve','calibration','weights',
             'leave_one_panel_out','probe_panels','probe_summary','common','trading_pairs','budgets']
    for name in names:
        actual = pd.read_csv(T/(name+'.csv'))
        expected = pd.read_csv(REF/(name+'.csv'))
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=False,
                                      rtol=1e-7,atol=1e-9,obj=name)
    print('PASS: 12 reference tables and matched 5k/10k estimates.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so that all validation checks are enabled.')
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='Analyze a new four-market run under results/')
    args = parser.parse_args()
    if args.run:
        if not args.run.replace('_','').replace('-','').isalnum():
            parser.error('Invalid run name')
        ARCHIVE = False
        DATA = ROOT/'results'/args.run/'data'
        T = DATA.parent/'tables'
        if not DATA.is_dir():
            parser.error('Run the collect step first.')
    T.mkdir(exist_ok=True)
    audit()
    probes()
    accounts()
    common_targets()
    if ARCHIVE:
        verify()
    else:
        # Quantify variation without treating different hardware or RNGs as an exact replay.
        deltas = []
        for name, keys in [('all_methods',['method']),('trading_pairs',['market','control','metric']),
                           ('probe_summary',['method']),('common',['market','control'])]:
            logged = pd.read_csv(REF/(name+'.csv')).set_index(keys)
            new = pd.read_csv(T/(name+'.csv')).set_index(keys)
            assert set(logged.index)==set(new.index)
            for k in logged.select_dtypes('number'):
                diff = (new[k]-logged[k]).abs()
                assert new[k].isna().sort_index().equals(logged[k].isna().sort_index())
                deltas.append(dict(table=name,metric=k,max_absolute_difference=diff.max()))
        save(pd.DataFrame(deltas),'comparison_to_archive')
        print('Retrained estimates and differences written to', T)
