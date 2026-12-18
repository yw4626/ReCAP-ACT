# Training input specification

The four NumPy archives contain model inputs derived from the fixed daily research panels. They contain no model weights, optimizer states, original OHLCV files, or future performance labels. They are loaded with `allow_pickle=False`. The loader verifies each file against [SHA256SUMS](SHA256SUMS).

| Field | Meaning |
|---|---|
| `dates` | Ordered trading sessions starting 2008-05-01. The first session on or after 2020-05-01 starts evaluation. |
| `assets` | Ordered risky asset identifiers. The engine prepends cash. |
| `features` | Float32 observations in asset-major order, 26 expanding-standardized features per asset. |
| `signals` | Six expanding-standardized cross-sectional means for the regime gate. |
| `change_points` | Zero-based session indices from the original sequential 20-session detector on unstandardized market aggregates. |
| `relatives` | Float64 gross growth factors from session t to t+1. These enter settlement after the action at t. The cash factor is one. |

DOW30 and NAS100 follow the fixed US research panels, NIKKEI30 follows the restored Japanese trading calendar, and COMMODITY_ETF uses separate price and adjusted-return channels. Source histories were assembled from historical Yahoo Finance quotes and local archives, with US volatility observations including the final Cboe VIX close. Constituent lists are fixed retrospective universes. Vendor revisions, delistings, and different trading calendars can change the experiment. The ETF and Japanese inputs retain a final 2025-04-30 session for alignment. Reported continuous accounts end on or before 2025-04-29.

## Optional rebuild from an aligned source panel

The bundled arrays are sufficient for training. To audit preprocessing with independently supplied data, use one CSV per market with one row per trading date and asset. Required columns are `date,tic,open,high,low,close,volume`. Use the same price basis and split adjustments as the original universe. DOW30 and NAS100 also need `vix`. COMMODITY_ETF needs `adjustment_growth`, the daily growth factor of the adjusted-close to close ratio, with 1 on the initial date. The other panels use the same return for both close channels. All tickers must have a complete common calendar.

```bash
python training/prepare_inputs.py COMMODITY_ETF aligned.csv rebuilt.npz
```

The output must be a new file. The script computes trailing indicators, cross-sectional turbulence, expanding standardization, the alarm sequence and price relatives. It does not fetch or redistribute vendor feeds. To compare a rebuild with a packaged input, compare each named array using NumPy, since ZIP metadata can change binary file checksums. Training uses the checksummed files in this directory.
