"""Rebuild the training tensors from a complete long-format, aligned market panel."""
from argparse import ArgumentParser
from pathlib import Path
import torch  # Load PyTorch DLLs before NumPy on Windows.
import numpy as np
import pandas as pd

from baseline import change_points, expanding_zscore, MARKET_FEATURE_COLUMNS
from panels import BUDGET


def indicators(frame):
    p = frame.sort_values('date').copy()
    close = p.close
    hi, lo = p.high, p.low
    p['macd'] = close.ewm(span=12,adjust=False).mean()-close.ewm(span=26,adjust=False).mean()
    bands = close.rolling(20,min_periods=1)
    spread = 2*bands.std().fillna(0)
    p['boll_ub'],p['boll_lb'] = bands.mean()+spread,bands.mean()-spread
    move = close.diff().fillna(0)
    gain = move.clip(lower=0).rolling(30).mean()
    loss = (-move).clip(lower=0).rolling(30).mean().clip(lower=1e-12)
    p['rsi_30'] = (100-100/(1+gain/loss)).fillna(50)
    typical = (hi+lo+close)/3
    window = typical.rolling(30,min_periods=1)
    mad = window.apply(lambda x: np.abs(x-x.mean()).mean(),raw=True)
    p['cci_30'] = (typical-window.mean())/(.015*mad).clip(lower=1e-12)
    up,down = hi.diff(),-lo.diff()
    true_range = pd.concat([hi-lo,hi-close.shift(),lo-close.shift()],axis=1).abs().max(axis=1)
    atr = true_range.rolling(30,min_periods=1).mean().clip(lower=1e-12)

    def directional(x,y):
        return 100*x.where((x>0)&(x>y),0.).rolling(30,min_periods=1).mean()/atr

    plus,minus = directional(up,down),directional(down,up)
    p['dx_30'] = 100*(plus-minus).abs()/(plus+minus).clip(lower=1e-12)
    for k in [30,60]:
        p[f'close_{k}_sma'] = close.rolling(k,min_periods=1).mean()
    for k in range(5,31,5):
        p[f'zd_{k}'] = close.pct_change(k).fillna(0.)
    for col in ['open','high','low']:
        p['z'+col] = p[col]/close-1
    p['zclose'] = close.pct_change().fillna(0.)
    p['zadjcp'] = (1+p.zclose)*p.adjustment_growth-1
    return p


def build(panel,name):
    cols = ['open','high','low','close','volume']
    f = panel.copy()
    f['date'] = pd.to_datetime(f.date)
    f[cols] = f[cols].astype('float64')
    f = f.sort_values(['date','tic']).reset_index(drop=True)
    if name in ('NIKKEI30','COMMODITY_ETF'):
        f['vix'] = 0.
    if name!='COMMODITY_ETF':
        f['adjustment_growth'] = 1.
    if f.duplicated(['date','tic']).any() or len(f)!=f.tic.nunique()*f.date.nunique():
        raise ValueError('Expected exactly one row per date and asset.')
    if not np.isfinite(f[cols+['vix','adjustment_growth']]).all().all() or (f.close<=0).any():
        raise ValueError('Incomplete or invalid panel')
    prices = f.pivot(index='date',columns='tic',values='close')
    daily = prices.pct_change().fillna(0.)
    turbulence = np.zeros(len(prices),np.float32)
    ridge = np.eye(len(prices.columns))*1e-6
    for t in range(5,len(prices)):
        history = daily.iloc[max(0,t-30):t]
        x = daily.iloc[t].to_numpy()-history.mean().to_numpy()
        turbulence[t] = x @ np.linalg.pinv(history.cov().to_numpy()+ridge) @ x
    f['turbulence'] = f.date.map(pd.Series(turbulence,index=prices.index))
    feats = pd.concat([indicators(g) for _,g in f.groupby('tic')]).sort_index()
    fields = ('macd boll_ub boll_lb rsi_30 cci_30 dx_30 close_30_sma close_60_sma '
              'zd_5 zd_10 zd_15 zd_20 zd_25 zd_30 zopen zhigh zlow zadjcp zclose '
              'vix turbulence').split()+cols
    z = feats.groupby('tic',sort=False)[fields].transform(expanding_zscore)
    raw = feats.groupby('date')[list(MARKET_FEATURE_COLUMNS)].mean()
    values = prices.to_numpy()
    return dict(assets=prices.columns.to_numpy(dtype=str),dates=prices.index.to_numpy(dtype='datetime64[D]'),
                features=z.to_numpy(np.float32).reshape(len(prices),-1),
                signals=expanding_zscore(raw).to_numpy(np.float32),
                change_points=np.array(change_points(raw.to_numpy()),np.int32),
                relatives=values[1:]/values[:-1])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('market',choices=BUDGET)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    result = build(pd.read_csv(args.source,dtype={'tic':str},float_precision='round_trip'),args.market)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**result)
