"""Sparplan-Backtest verschiedener Allokationsstrategien (EUR, Monatsdaten).

Annahmen: 750 EUR/Monat, jaehrliches Rebalancing, Produktkosten abgezogen,
keine Steuern, keine Transaktionskosten. Aufruf: python3 backtest.py
"""
import json
import numpy as np
import pandas as pd

RATE = 750
px = pd.read_csv('data/monatsdaten_eur.csv', index_col=0, parse_dates=True)
ret = px.pct_change()

# Geldmarkt: EUR-Tagesgeldsatz (Jahresmittel, gerundet), ab 12/2022 echter Geldmarkt-ETF
EUR_RATE = {1996: 3.3, 1997: 3.3, 1998: 3.5, 1999: 2.7, 2000: 4.1, 2001: 4.4, 2002: 3.3, 2003: 2.3,
            2004: 2.05, 2005: 2.1, 2006: 2.8, 2007: 3.9, 2008: 3.9, 2009: 0.7, 2010: 0.4, 2011: 0.9,
            2012: 0.2, 2013: 0.1, 2014: 0.1, 2015: -0.1, 2016: -0.3, 2017: -0.35, 2018: -0.36,
            2019: -0.4, 2020: -0.46, 2021: -0.48, 2022: 0.0}
cash = pd.Series([EUR_RATE.get(d.year, 0) / 1200 for d in ret.index], index=ret.index)
cash[ret['XEON'].notna()] = ret['XEON'].dropna()
ret['CASH'] = cash

# Kostenabzug p.a. fuer Index-Zeitreihen (ETF-TER + Quellensteuer-Nachteil); ETFs sind bereits netto
COST = {'SP500': 0.30, 'NDX': 0.35, 'R2000': 0.45, 'R2000G': 0.45, 'GOLD': 0.15, 'BTC': 0.25}
for k, c in COST.items():
    ret[k] = ret[k] - c / 1200


def static(weights, r):
    """Zeitgewichteter Strategie-Index mit jaehrlichem Rebalancing (Januar)."""
    w0 = pd.Series(weights, dtype=float)
    w0 = w0 / w0.sum()
    w, out = w0.copy(), []
    for d, row in r[w0.index].iterrows():
        if d.month == 1:
            w = w0.copy()
        g = w * (1 + row)
        out.append(g.sum() - 1)
        w = g / g.sum()
    return pd.Series(out, index=r.index)


def trend(asset, r, n=10):
    """Trendfolge nach Faber: investiert, wenn Kurs > 10-Monats-Durchschnitt, sonst Geldmarkt."""
    idx = (1 + ret[asset].fillna(0)).cumprod()
    sig = (idx > idx.rolling(n).mean()).shift(1).reindex(r.index).fillna(False).astype(bool)
    return pd.Series(np.where(sig, r[asset], r['CASH']), index=r.index)


def irr(values_in, end_value):
    """Geldgewichtete Rendite p.a. eines Sparplans (Einzahlung am Monatsanfang)."""
    n = len(values_in)
    lo, hi = -0.05, 0.10
    for _ in range(80):
        m = (lo + hi) / 2
        fv = sum(v * (1 + m) ** (n - i) for i, v in enumerate(values_in))
        lo, hi = (m, hi) if fv < end_value else (lo, m)
    return (1 + m) ** 12 - 1


def plan(r, rate=RATE):
    """Depotwert-Verlauf eines Sparplans: Einzahlung am Monatsanfang, dann Monatsrendite."""
    v, out = 0.0, []
    for x in r:
        v = (v + rate) * (1 + x)
        out.append(v)
    return pd.Series(out, index=r.index)


def stats(r):
    idx = (1 + r).cumprod()
    dd = idx / idx.cummax() - 1
    uw, cur = 0, 0
    for x in dd:
        cur = cur + 1 if x < 0 else 0
        uw = max(uw, cur)
    v = plan(r)
    yrs = len(r) / 12
    return {
        'cagr': idx.iloc[-1] ** (1 / yrs) - 1, 'vol': r.std() * 12 ** 0.5, 'maxdd': dd.min(),
        'worst12': (idx / idx.shift(12) - 1).min(), 'underwater_m': uw,
        'eingezahlt': RATE * len(r), 'endwert': v.iloc[-1], 'irr': irr([RATE] * len(r), v.iloc[-1]),
    }


def rolling(r, months):
    res = []
    for s in range(0, len(r) - months + 1):
        w = r.iloc[s:s + months]
        res.append(irr([RATE] * months, plan(w).iloc[-1]))
    return np.array(res)


def glide(r, rc, months, g=60):
    """Ablaufmanagement: in den letzten g Monaten Aktienquote linear von 100 % auf 0 %."""
    v_r, v_c = 0.0, 0.0
    for i in range(months):
        left = months - i
        target = min(1.0, left / g)
        tot = v_r + v_c + RATE
        v_r, v_c = tot * target, tot * (1 - target)
        v_r *= 1 + r.iloc[i]
        v_c *= 1 + rc.iloc[i]
    return v_r + v_c


def run(name, start, strategies, horizons=()):
    r = ret.loc[start:]
    table, curves, plans, roll = {}, {}, {}, {}
    for label, spec in strategies.items():
        s = trend(spec[1], r) if isinstance(spec, tuple) else static(spec, r)
        assert s.notna().all(), label
        table[label] = stats(s)
        curves[label] = ((1 + s).cumprod()).round(4).tolist()
        plans[label] = plan(s).round(0).tolist()
        roll[label] = {h: rolling(s, h * 12) for h in horizons}
    df = pd.DataFrame(table).T
    print(f'\n=== {name}: {r.index[0]:%m/%Y} - {r.index[-1]:%m/%Y} ({len(r) / 12:.1f} Jahre) ===')
    show = df.copy()
    for c in ['cagr', 'vol', 'maxdd', 'worst12', 'irr']:
        show[c] = (show[c] * 100).round(1)
    show[['eingezahlt', 'endwert']] = show[['eingezahlt', 'endwert']].round(0)
    print(show.to_string())
    for h in horizons:
        print(f'\nRollierende {h}-Jahres-Sparplaene ({len(next(iter(roll.values()))[h])} Startmonate): Rendite p.a. min / median / max, Endwert min / median')
        for label in strategies:
            x = roll[label][h]
            fv = lambda i: sum(RATE * (1 + ((1 + i) ** (1 / 12) - 1)) ** (h * 12 - k) for k in range(h * 12))
            print(f'  {label:42s} {x.min() * 100:5.1f} {np.median(x) * 100:5.1f} {x.max() * 100:5.1f}   {fv(x.min()):>9,.0f} {fv(np.median(x)):>9,.0f}')
    return {'name': name, 'dates': [d.strftime('%Y-%m') for d in r.index], 'stats': df.to_dict('index'),
            'curves': curves, 'plans': plans,
            'rolling': {l: {str(h): [round(float(np.quantile(v, q)), 4) for q in (0, .25, .5, .75, 1)] for h, v in d.items()} for l, d in roll.items()}}


LONG = {
    'Aktien breit (S&P 500)': {'SP500': 100},
    '60/40 Aktien/Geldmarkt': {'SP500': 60, 'CASH': 40},
    'Allwetter light (40 Aktien/20 Gold/40 Geldmarkt)': {'SP500': 40, 'GOLD': 20, 'CASH': 40},
    'Nasdaq-100 pur': {'NDX': 100},
    'Kern + Tech-Tilt (70/30)': {'SP500': 70, 'NDX': 30},
    'Kern + Tech + Small Caps (55/25/20)': {'SP500': 55, 'NDX': 25, 'R2000': 20},
    'Zielportfolio-Proxy (45/25/20 + 10 Gold)': {'SP500': 45, 'NDX': 25, 'R2000': 20, 'GOLD': 10},
    'Trendfolge S&P 500 (10-Monats-Linie)': ('trend', 'SP500'),
    'Trendfolge Nasdaq-100 (10-Monats-Linie)': ('trend', 'NDX'),
}
SHORT = {
    'MSCI World': {'WORLD': 100},
    '70/30 World/EM': {'WORLD': 70, 'EM': 30},
    '60/40 World/Euro-Staatsanleihen': {'WORLD': 60, 'BOND': 40},
    'Nasdaq-100 ETF': {'NDX_ETF': 100},
    'Kern + Tech-Tilt (70/30)': {'WORLD': 70, 'NDX_ETF': 30},
    'Innovations-Korb pur (ARKK als Proxy)': {'ARKK': 100},
    'Zielportfolio ETF-Teil (ohne Satellit, ohne BTC)': {'WORLD': 50, 'EM': 5, 'NDX_ETF': 25, 'R2000': 12, 'GOLD': 8},
    'Zielportfolio mit 5 % Bitcoin': {'WORLD': 47.5, 'EM': 5, 'NDX_ETF': 24, 'R2000': 11.5, 'GOLD': 7, 'BTC': 5},
    'Zielportfolio komplett (15 % Satellit = ARKK)': {'WORLD': 40, 'EM': 5, 'NDX_ETF': 20, 'R2000': 10, 'GOLD': 5, 'BTC': 5, 'ARKK': 15},
}

if __name__ == '__main__':
    out = {'long': run('Langfrist-Test (Index-Proxys)', '1997-07', LONG, horizons=(10, 20)),
           'dotcom': run('Stresstest Start am Dotcom-Hoch', '2000-01', LONG),
           'short': run('Produkt-Test (echte UCITS-ETFs)', '2014-11', SHORT)}

    # Ablaufmanagement fuer die 25-%-Tranche (Ziel: Alter 21 = 20 Jahre Sparplan)
    r = ret.loc['1997-07':]
    print('\n=== Ablaufmanagement: 20-Jahres-Sparplan, letzte 5 Jahre gleitend in Geldmarkt ===')
    out['glide'] = {}
    for label in ['Aktien breit (S&P 500)', 'Zielportfolio-Proxy (45/25/20 + 10 Gold)', 'Nasdaq-100 pur']:
        s = static(LONG[label], r)
        a, b, worst = [], [], []
        for st in range(len(r) - 240 + 1):
            w = s.iloc[st:st + 240]
            p = plan(w)
            a.append(p.iloc[-1])
            b.append(glide(w, r['CASH'].iloc[st:st + 240], 240))
            worst.append((p.iloc[-36:] / p.iloc[-36:].cummax().shift(1).fillna(p.iloc[-36]) - 1).min())
        a, b = np.array(a), np.array(b)
        o = {'n': len(a), 'voll_min': a.min(), 'voll_median': np.median(a), 'gleit_min': b.min(), 'gleit_median': np.median(b),
             'gleit_besser_anteil': float((b > a).mean()), 'max_rueckgang_letzte_3J': float(min(worst))}
        out['glide'][label] = o
        print(f'  {label:42s} voll investiert: min {a.min():>9,.0f} median {np.median(a):>9,.0f} | mit Gleitpfad: min {b.min():>9,.0f} median {np.median(b):>9,.0f} | Gleitpfad besser in {(b > a).mean() * 100:.0f} % | groesster Rueckgang letzte 3 J.: {min(worst) * 100:.0f} %')

    # Unabhaengig vom Sparplan: Was passiert mit einem fertigen Depot in den letzten 5 Jahren?
    print('\n=== Letzte 5 Jahre vor Entnahme (alle 5-Jahres-Fenster): Endwert je 100 EUR ===')
    out['last5'] = {}
    for label in ['Aktien breit (S&P 500)', 'Zielportfolio-Proxy (45/25/20 + 10 Gold)', 'Nasdaq-100 pur']:
        s = static(LONG[label], r)
        full, gl = [], []
        for st in range(len(r) - 60 + 1):
            w, c = s.iloc[st:st + 60], r['CASH'].iloc[st:st + 60]
            full.append(100 * (1 + w).prod())
            vr, vc = 100.0, 0.0
            for i in range(60):
                tot = vr + vc
                vr, vc = tot * (60 - i) / 60, tot * i / 60
                vr *= 1 + w.iloc[i]
                vc *= 1 + c.iloc[i]
            gl.append(vr + vc)
        full, gl = np.array(full), np.array(gl)
        q = lambda x: [round(float(np.quantile(x, p)), 1) for p in (0, .1, .5, .9, 1)]
        out['last5'][label] = {'n': len(full), 'voll': q(full), 'gleit': q(gl), 'verlust_voll': float((full < 100).mean()), 'verlust_gleit': float((gl < 100).mean())}
        print(f'  {label:42s} voll: {q(full)} Verlust in {(full < 100).mean() * 100:.0f} % | Gleitpfad: {q(gl)} Verlust in {(gl < 100).mean() * 100:.0f} %  (min/10%/median/90%/max, n={len(full)})')
    json.dump(out, open('data/ergebnisse.json', 'w'))
