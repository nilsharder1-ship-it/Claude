"""Faktor- und Sektor-Studie: Schlagen Long-only-Faktorportfolios den Markt?

Daten: Kenneth R. French Data Library (data/french, Monatsrenditen in USD, wertgewichtet).
Aufruf: python3 faktoren.py
"""
import io
import json
import re
import numpy as np
import pandas as pd

D = 'data/french/'


def table(name, marker=None):
    """Liest die erste (oder die mit `marker` beginnende) Monatstabelle einer French-CSV."""
    lines = open(D + name + '.csv', encoding='latin-1').read().splitlines()
    start = 0
    if marker:
        start = next(i for i, l in enumerate(lines) if re.search(marker, l)) + 1
    hdr = next(i for i in range(start, len(lines)) if lines[i].startswith(','))
    rows = []
    for l in lines[hdr + 1:]:
        if not re.match(r'^\s*\d{6}\s*,', l):
            break
        rows.append(l)
    df = pd.read_csv(io.StringIO(lines[hdr] + '\n' + '\n'.join(rows)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str), format='%Y%m') + pd.offsets.MonthEnd(0)
    df.columns = [c.strip() for c in df.columns]
    return df.replace([-99.99, -999], np.nan) / 100


VW = VWA = r'Value Weight(ed)? Returns\s*-- Monthly'
COST = {'Momentum': 0.40}          # Mehrkosten p.a. ggü. Markt-ETF (TER + Umschichtung), sonst 0,20 %
DEFAULT_COST = 0.20


def net(s, name):
    return s - COST.get(name, DEFAULT_COST) / 1200


def analyse(P, mkt, label, splits):
    """Kennzahlen jedes Portfolios relativ zum Markt."""
    out = {}
    P = P.dropna()
    mkt = mkt.reindex(P.index)
    yrs = len(P) / 12
    cg = lambda s: (1 + s).prod() ** (12 / len(s)) - 1
    dd = lambda s: ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()
    print(f'\n=== {label}: {P.index[0]:%m/%Y} - {P.index[-1]:%m/%Y} ({yrs:.0f} Jahre); Markt {cg(mkt) * 100:.1f} % p.a., max. Einbruch {dd(mkt) * 100:.0f} % ===')
    print(f"{'':28s} {'Mehrrendite':>11s} {'t-Wert':>6s} {'TE':>5s} {'MaxDD':>6s} | {'10J: Sieg%':>10s} {'schlecht.':>9s} | {'20J: Sieg%':>10s} {'schlecht.':>9s} {'Median':>7s} | " + ' '.join(f'{a[:4]}-{b[:4]}' for a, b in splits))
    for c in P.columns:
        ex = P[c] - mkt
        row = {'mehrrendite': cg(P[c]) - cg(mkt), 't': ex.mean() / ex.std() * len(ex) ** 0.5, 'te': ex.std() * 12 ** 0.5,
               'maxdd': dd(P[c]), 'vol': P[c].std() * 12 ** 0.5}
        for h in (10, 20):
            n = h * 12
            rel = ((1 + P[c]).rolling(n).apply(np.prod, raw=True) ** (1 / h)) - ((1 + mkt).rolling(n).apply(np.prod, raw=True) ** (1 / h))
            rel = rel.dropna()
            row[f'win{h}'] = float((rel > 0).mean()); row[f'worst{h}'] = float(rel.min()); row[f'med{h}'] = float(rel.median())
            row[f'q{h}'] = [float(rel.quantile(q)) for q in (0, .25, .5, .75, 1)]
        row['splits'] = {f'{a[:4]}-{b[:4]}': cg(P[c][a:b]) - cg(mkt[a:b]) for a, b in splits}
        out[c] = row
        print(f"{c:28s} {row['mehrrendite'] * 100:+10.2f}% {row['t']:6.1f} {row['te'] * 100:4.1f}% {row['maxdd'] * 100:5.0f}% | {row['win10'] * 100:9.0f}% {row['worst10'] * 100:+8.1f}% | {row['win20'] * 100:9.0f}% {row['worst20'] * 100:+8.1f}% {row['med20'] * 100:+6.1f}% | " + ' '.join(f'{v * 100:+8.1f}%' for v in row['splits'].values()))
    return {'start': f'{P.index[0]:%Y-%m}', 'end': f'{P.index[-1]:%Y-%m}', 'markt_cagr': cg(mkt), 'markt_maxdd': dd(mkt), 'rows': out}


res = {}

# ---------- A) USA seit 1963, Long-only ----------
ff = table('F-F_Research_Data_5_Factors_2x3')
mkt = (ff['Mkt-RF'] + ff['RF'])['1963-07':]
us = pd.DataFrame({
    'Value': table('Portfolios_Formed_on_BE-ME', VW)['Hi 30'],
    'Quality': table('Portfolios_Formed_on_OP', VW)['Hi 30'],
    'Momentum': table('6_Portfolios_ME_Prior_12_2', VWA)['BIG HiPRIOR'],
    'Hohe Dividende': table('Portfolios_Formed_on_D-P', VW)['Hi 30'],
    'Low Volatility': table('Portfolios_Formed_on_VAR', VW)['Lo 20'],
    'Small Caps': table('Portfolios_Formed_on_ME', VW)['Lo 30'],
    'Small Value': table('6_Portfolios_2x3', VWA)['SMALL HiBM'],
})['1963-07':]
us = pd.DataFrame({c: net(us[c], c) for c in us})
us['Multi-Faktor (V+Q+M)'] = us[['Value', 'Quality', 'Momentum']].mean(axis=1)
us['Quality + Momentum'] = us[['Quality', 'Momentum']].mean(axis=1)
us['70 Markt / 30 Multi-Faktor'] = 0.7 * mkt + 0.3 * us['Multi-Faktor (V+Q+M)']
SPL = [('1963-07', '1999-12'), ('2000-01', '2012-12'), ('2013-01', '2026-12')]
res['us'] = analyse(us, mkt, 'USA Long-only-Faktoren (nach Mehrkosten)', SPL)

# ---------- B) Industrielaender seit 1990, grosse Unternehmen ----------
d5 = table('Developed_5_Factors')
dm = d5['Mkt-RF'] + d5['RF']
dev = pd.DataFrame({
    'Value': table('Developed_6_Portfolios_ME_BE-ME', VWA)['BIG HiBM'],
    'Quality': table('Developed_6_Portfolios_ME_OP', VWA)['BIG HiOP'],
    'Momentum': table('Developed_6_Portfolios_ME_Prior_12_2', VWA)['BIG HiPRIOR'],
    'Small Value': table('Developed_6_Portfolios_ME_BE-ME', VWA)['SMALL HiBM'],
}).dropna()
dev = pd.DataFrame({c: net(dev[c], c) for c in dev})
dev['Multi-Faktor (V+Q+M)'] = dev[['Value', 'Quality', 'Momentum']].mean(axis=1)
dev['Quality + Momentum'] = dev[['Quality', 'Momentum']].mean(axis=1)
dm = dm.reindex(dev.index)
dev['70 Markt / 30 Multi-Faktor'] = 0.7 * dm + 0.3 * dev['Multi-Faktor (V+Q+M)']
eu = table('Europe_5_Factors'); em = table('Emerging_5_Factors')
dev['Region Europa'] = (eu['Mkt-RF'] + eu['RF']).reindex(dev.index)
dev['Region Schwellenlaender'] = (em['Mkt-RF'] + em['RF']).reindex(dev.index)
res['dev'] = analyse(dev.dropna(), dm, 'Industrielaender, grosse Unternehmen (nach Mehrkosten)', [('1990-07', '2006-12'), ('2007-01', '2016-12'), ('2017-01', '2026-12')])

# ---------- C) Branchen USA seit 1963 ----------
ind = table('12_Industry_Portfolios', VW)['1963-07':]
names = {'NoDur': 'Basiskonsum', 'Durbl': 'Gebrauchsgueter', 'Manuf': 'Industrie', 'Enrgy': 'Energie', 'Chems': 'Chemie',
         'BusEq': 'Technologie', 'Telcm': 'Telekom', 'Utils': 'Versorger', 'Shops': 'Handel', 'Hlth': 'Gesundheit', 'Money': 'Finanzen', 'Other': 'Sonstige'}
ind = ind.rename(columns=names) - DEFAULT_COST / 1200
res['ind'] = analyse(ind, mkt, 'US-Branchen (nach Mehrkosten)', SPL)

# Persistenz: Sagt die Mehrrendite der letzten 10 Jahre die der naechsten 10 Jahre voraus?
def persist(P, m, h=120):
    cors, top = [], []
    for s in range(0, len(P) - 2 * h + 1, 12):
        a = (1 + P.iloc[s:s + h]).prod() ** (12 / h) - (1 + m.iloc[s:s + h]).prod() ** (12 / h)
        b = (1 + P.iloc[s + h:s + 2 * h]).prod() ** (12 / h) - (1 + m.iloc[s + h:s + 2 * h]).prod() ** (12 / h)
        cors.append(a.rank().corr(b.rank()))
        top.append(b[a.idxmax()])
    return float(np.mean(cors)), float(np.mean(top)), float((np.array(top) > 0).mean())
c, t, w = persist(ind, mkt)
print(f'\nBranchen-Persistenz (10 J. -> naechste 10 J.): Rangkorrelation {c:+.2f}; beste Branche der Vorperiode danach {t * 100:+.2f} % p.a. ggue. Markt, schlaegt den Markt in {w * 100:.0f} % der Faelle')
res['ind_persist'] = {'rangkorr': c, 'top_danach': t, 'top_sieg': w}
F = ['Value', 'Quality', 'Momentum', 'Hohe Dividende', 'Low Volatility', 'Small Caps']
c, t, w = persist(us[F], mkt)
print(f'Faktor-Persistenz   (10 J. -> naechste 10 J.): Rangkorrelation {c:+.2f}; bester Faktor der Vorperiode danach {t * 100:+.2f} % p.a. ggue. Markt, schlaegt den Markt in {w * 100:.0f} % der Faelle')
res['fak_persist'] = {'rangkorr': c, 'top_danach': t, 'top_sieg': w}

# ---------- D) Echte UCITS-ETFs und dein Core-Satellite-Vorschlag (EUR, 11/2014-10/2026) ----------
px = pd.read_csv('data/monatsdaten_eur.csv', index_col=0, parse_dates=True)
r = px.pct_change().loc['2014-11':]
for k, cst in {'SP500': .30, 'R2000': .45, 'R2000G': .45, 'GOLD': .15, 'BTC': .25, 'EUROPE': .15, 'TOP50': .30}.items():
    r[k] = r[k] - cst / 1200
from backtest import static, plan, irr, RATE
def row(s):
    idx = (1 + s).cumprod(); v = plan(s)
    return {'cagr': idx.iloc[-1] ** (12 / len(s)) - 1, 'vol': s.std() * 12 ** .5, 'maxdd': (idx / idx.cummax() - 1).min(),
            'endwert': v.iloc[-1], 'irr': irr([RATE] * len(s), v.iloc[-1])}
live = {k: row(r[c]) for k, c in {'MSCI World': 'WORLD', 'World Quality (ETF)': 'Q_ETF', 'World Value (ETF)': 'V_ETF',
        'World Momentum (ETF)': 'M_ETF', 'World Health Care (ETF)': 'HC_ETF', 'Nasdaq-100 (ETF)': 'NDX_ETF', 'Europa (STOXX 600)': 'EUROPE', 'Schwellenlaender (ETF)': 'EM'}.items()}
PF = {
    'MSCI World (Messlatte)': {'WORLD': 100},
    'Einfach: 80 World / 20 Nasdaq-100': {'WORLD': 80, 'NDX_ETF': 20},
    'Faktor-Kern: World + Quality + Momentum + Value': {'WORLD': 40, 'Q_ETF': 20, 'M_ETF': 20, 'V_ETF': 20},
    'Faktor-Kern: World + Quality + Momentum': {'WORLD': 50, 'Q_ETF': 25, 'M_ETF': 25},
    'World + 15 % Health Care': {'WORLD': 85, 'HC_ETF': 15},
    'Dein Kern allein (World 40/Europa 10/Small 10/EM 10)': {'WORLD': 40, 'EUROPE': 10, 'R2000': 10, 'EM': 10},
    'Dein Vorschlag: Kern 70 + Nasdaq 15 + High Beta 15': {'WORLD': 40, 'EUROPE': 10, 'R2000': 10, 'EM': 10, 'NDX_ETF': 15, 'ARKK': 15},
    'Dein Vorschlag mit Faktor-Kern': {'WORLD': 20, 'Q_ETF': 10, 'M_ETF': 10, 'EUROPE': 10, 'R2000': 10, 'EM': 10, 'NDX_ETF': 15, 'ARKK': 15},
    'Bisherige Empfehlung (ohne Gold/BTC)': {'WORLD': 45, 'EM': 5, 'NDX_ETF': 22, 'R2000': 11, 'ARKK': 17},
}
pf = {k: row(static(w, r)) for k, w in PF.items()}
for title, t in (('Einzelne ETFs', live), ('Portfolios', pf)):
    print(f'\n=== {title}, EUR, 11/2014-10/2026 ===')
    for k, v in t.items():
        print(f"{k:54s} {v['cagr'] * 100:5.1f}% p.a.  Vol {v['vol'] * 100:4.1f}%  MaxDD {v['maxdd'] * 100:4.0f}%  Sparplan {v['endwert']:>8,.0f} EUR ({v['irr'] * 100:.1f}%)")
res['live'] = live; res['pf'] = pf
json.dump(res, open('data/faktoren.json', 'w'))
