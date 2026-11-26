"""Baut aus den TradingView-Tageskursen (JSON) einen Monatsend-Datensatz in EUR."""
import json, glob, sys
import pandas as pd

src = sys.argv[1]
ser = {}
for f in glob.glob(src + '/*.txt'):
    j = json.load(open(f))
    if j['interval'] != '1D':
        continue
    s = pd.Series(j['bars']['c'], index=pd.to_datetime(j['bars']['t'], unit='s').normalize())
    ser[j['symbol']] = s[~s.index.duplicated(keep='last')]
d = pd.DataFrame(ser).sort_index().ffill(limit=5)
m = d.resample('ME').last()
m = m[m.index <= '2026-10-31']           # letzter vollständiger Monat
fx = m['FX_IDC:EURUSD']
out = pd.DataFrame(index=m.index)
out['SP500'] = m['SP:SPXTR'] / fx                       # S&P 500 Total Return in EUR
# Nasdaq-100: Kursindex bis 11/2006, danach Total-Return-Index (verkettet)
ndx, xndx = m['NASDAQ:NDX'], m['NASDAQ:XNDX']
first = xndx.first_valid_index()
nd = xndx.copy()
nd[nd.index < first] = ndx[ndx.index < first] * (xndx[first] / ndx[first])
out['NDX'] = nd / fx
out['R2000'] = m['FTSE:RUTTR'] / fx
out['R2000G'] = m['FTSE:RUOTR'] / fx
out['GOLD'] = m['TVC:GOLD'] / fx
out['BTC'] = m['BITSTAMP:BTCUSD'] / fx
out['ARKK'] = m['CBOE:ARKK'] / fx
out['WORLD'] = m['XETR:EUNL']
out['NDX_ETF'] = m['XETR:SXRV']
out['EM'] = m['XETR:IS3N']
out['BOND'] = m['SWB:DBXN']
out['XEON'] = m['XETR:XEON']
out.round(4).to_csv('kinderdepot/data/monatsdaten_eur.csv')
print(out.apply(lambda c: pd.Series({'start': c.first_valid_index().date(), 'n': c.count(), 'first': c.dropna().iloc[0], 'last': c.dropna().iloc[-1], 'maxgap': c.loc[c.first_valid_index():].isna().sum()})).T)
print(out.pct_change().abs().max())
