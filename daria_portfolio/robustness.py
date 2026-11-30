#!/usr/bin/env python3
"""
robustness.py – Robustheits- und Out-of-Sample-Prüfungen zu backtest.py
  1) Vergleich gegen den investierbaren World-ETF (fairer Massstab) inkl. Teilperioden
  2) Parametersensitivität der taktischen Regeln
  3) Sample B: French Developed-Faktorportfolios 1990-07..2026-09 (sauber, ohne Spleissung)
  4) Sample C: USA 1927..2026 (USD): Faktoren, Mega Caps, Low Vol, "heisse Branchen" (Themen-Proxy), Trendregel
  5) Sparplan-, Glidepath- und 40-Jahres-Bootstrap-Auswertungen für Kandidatenportfolios
"""
import os
import numpy as np
import pandas as pd
import backtest as bt
from backtest import N, T, A, X, BM, CASH, CPI, cagr, rolling_cagr, max_dd, fixed_mix, sma_timing, dual_momentum, plan_endwealth

R = bt.R
P = bt.P
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 50)
pc = lambda x: round(100 * x, 2)

S = bt.build(N)
ETF = S["World-ETF (100 % Aktien Industrieländer)"]

# ---------------------------------------------------------------- 1) gegen World-ETF, Teilperioden
rows = []
periods = [("1975-1989", "1975-01", "1989-12"), ("1990-1999", "1990-01", "1999-12"), ("2000-2009", "2000-01", "2009-12"),
           ("2010-2019", "2010-01", "2019-12"), ("2020-2026", "2020-01", "2026-09"), ("2007-2026 (ab Faber)", "2007-01", "2026-09"),
           ("2014-2026 (ab Antonacci)", "2014-01", "2026-09")]
for k, r in S.items():
    r = r.dropna()
    b = ETF.reindex(r.index)
    row = {"Strategie": k, "Mehrrendite_vs_ETF": cagr(r) - cagr(b), "MaxDD": max_dd(r)[0], "MaxDD_ETF": max_dd(b)[0]}
    act = r - b
    row["t_Stat"] = act.mean() / (act.std() / np.sqrt(len(act))) if act.std() > 0 else np.nan
    for yrs in (20, 10):
        d = (rolling_cagr(r, yrs * 12) - rolling_cagr(b, yrs * 12)).dropna()
        if len(d):
            row[f"R{yrs}_Anteil_vorn"] = (d > 0).mean()
            row[f"R{yrs}_Mittel"] = d.mean()
            row[f"R{yrs}_Min"] = d.min()
            st = d[d.index >= pd.Period("2000-01") + yrs * 12 - 1]
            row[f"R{yrs}_Anteil_vorn_Start_ab_2000"] = (st > 0).mean() if len(st) else np.nan
    for lab, a_, b_ in periods:
        rr, bb = r.loc[a_:b_], b.loc[a_:b_]
        row[lab] = cagr(rr) - cagr(bb) if len(rr) >= 36 else np.nan
    rows.append(row)
vs = pd.DataFrame(rows).set_index("Strategie")
vs.to_csv(os.path.join(R, "vergleich_vs_world_etf_teilperioden.csv"))

# ---------------------------------------------------------------- 2) Parametersensitivität taktisch
rows = []
for n in (6, 8, 10, 12, 14):
    r = sma_timing("WORLD", N, n)
    b = ETF.reindex(r.index)
    rows.append({"Regel": f"SMA{n} World", "CAGR": cagr(r), "Mehrrendite": cagr(r) - cagr(b), "MaxDD": max_dd(r)[0],
                 "2010-2026": cagr(r.loc["2010-01":]) - cagr(b.loc["2010-01":]), "2007-2026": cagr(r.loc["2007-01":]) - cagr(b.loc["2007-01":]),
                 "Wechsel_pa": (pd.Series(np.where((1 + N["WORLD"]).cumprod() > (1 + N["WORLD"]).cumprod().rolling(n).mean(), 1, 0)).diff().abs().sum()) / (len(r) / 12)})
for look in (6, 9, 12):
    r = dual_momentum(N, look=look)
    b = ETF.reindex(r.index)
    rows.append({"Regel": f"Dual Momentum {look}M", "CAGR": cagr(r), "Mehrrendite": cagr(r) - cagr(b), "MaxDD": max_dd(r)[0],
                 "2010-2026": cagr(r.loc["2010-01":]) - cagr(b.loc["2010-01":]), "2007-2026": cagr(r.loc["2007-01":]) - cagr(b.loc["2007-01":])})
r = dual_momentum(N, a="WORLD", b="WORLD", look=12)
b = ETF.reindex(r.index)
rows.append({"Regel": "Absolutes Momentum 12M World (ohne US/exUS-Wahl)", "CAGR": cagr(r), "Mehrrendite": cagr(r) - cagr(b), "MaxDD": max_dd(r)[0],
             "2010-2026": cagr(r.loc["2010-01":]) - cagr(b.loc["2010-01":]), "2007-2026": cagr(r.loc["2007-01":]) - cagr(b.loc["2007-01":])})
tac = pd.DataFrame(rows).set_index("Regel")
tac.to_csv(os.path.join(R, "taktik_parametersensitivitaet.csv"))

# ---------------------------------------------------------------- 3) Sample B: Developed-Faktoren 1990-07+
FD = pd.read_csv(os.path.join(P, "returns_chf_developed_factors_1990.csv"), index_col=0)
FD.index = pd.PeriodIndex(FD.index, freq="M")
costB = {"D_SV": 0.0099, "D_BV": 0.0050, "D_BQ": 0.0040, "D_BM": 0.0085, "D_SQ": 0.0099, "D_SM": 0.0120, "D_BG": 0.0030, "D_SG": 0.0080}
mkt = FD["D_MKT"] - 0.0010 / 12
rows = []
labB = {"D_SV": "Small Value", "D_BV": "Large Value", "D_BQ": "Large Quality (hohe OP)", "D_BM": "Large Momentum", "D_SQ": "Small Quality",
        "D_SM": "Small Momentum", "D_BG": "Large Growth", "D_SG": "Small Growth"}
for c, lab in labB.items():
    r = (FD[c] - costB[c] / 12).dropna()
    g = FD[c].dropna()
    b = mkt.reindex(r.index)
    d20 = (rolling_cagr(r, 240) - rolling_cagr(b, 240)).dropna()
    d10 = (rolling_cagr(r, 120) - rolling_cagr(b, 120)).dropna()
    act = r - b
    rows.append({"Portfolio": lab, "Start": str(r.index[0]), "Kostenabschlag_pa": costB[c], "Brutto_Mehrrendite": cagr(g) - cagr(FD["D_MKT"].reindex(g.index)),
                 "Netto_Mehrrendite": cagr(r) - cagr(b), "t_Stat_netto": act.mean() / (act.std() / np.sqrt(len(act))),
                 "TE": act.std() * np.sqrt(12), "MaxDD": max_dd(r)[0], "MaxDD_Markt": max_dd(b)[0],
                 "1990-2006": cagr(r.loc[:"2006-12"]) - cagr(b.loc[:"2006-12"]), "2007-2020": cagr(r.loc["2007-01":"2020-12"]) - cagr(b.loc["2007-01":"2020-12"]),
                 "2021-2026": cagr(r.loc["2021-01":]) - cagr(b.loc["2021-01":]), "2010-2026": cagr(r.loc["2010-01":]) - cagr(b.loc["2010-01":]),
                 "R20_Fenster": len(d20), "R20_Anteil_vorn": (d20 > 0).mean(), "R20_Min": d20.min(), "R20_Mittel": d20.mean(),
                 "R10_Anteil_vorn": (d10 > 0).mean(), "R10_Min": d10.min(),
                 "schlechteste_relative_Phase": (np.log1p(r) - np.log1p(b)).cumsum().pipe(lambda s: np.expm1((s - s.cummax()).min()))})
sb = pd.DataFrame(rows).set_index("Portfolio")
sb.to_csv(os.path.join(R, "sampleB_developed_faktoren_1990.csv"))

# ---------------------------------------------------------------- 4) Sample C: USA 1927+
U = pd.read_csv(os.path.join(P, "returns_usd_us_factors_1926.csv"), index_col=0)
U.index = pd.PeriodIndex(U.index, freq="M")
I49 = pd.read_csv(os.path.join(P, "returns_usd_us_49industries.csv"), index_col=0)
I49.index = pd.PeriodIndex(I49.index, freq="M")
um = U["U_MKT"] - 0.0005 / 12


def hot_industries(look=60, top=5, hot=True):
    idx = (1 + I49.fillna(0)).cumprod().where(I49.notna())
    mom = idx / idx.shift(look) - 1
    out, picks = {}, None
    for i in range(look, len(I49) - 1):
        m, nxt = I49.index[i], I49.index[i + 1]
        if picks is None or m.month == 12:
            s = mom.iloc[i].dropna()
            picks = (s.nlargest(top) if hot else s.nsmallest(top)).index
        out[nxt] = I49.loc[nxt, picks].mean()
    return pd.Series(out)


def sma_us(n=10):
    idx = (1 + U["U_MKT"]).cumprod()
    sig = (idx > idx.rolling(n).mean()).shift(1)
    r = pd.Series(np.where(sig.fillna(False), U["U_MKT"], U["RF_US"]), index=U.index)
    r = r - sig.astype(float).diff().abs().fillna(0) * 0.0010
    return r.iloc[n:]


candC = {
    "Small Value (Papier −1.0 % Kosten)": U["U_SV"] - 0.0100 / 12,
    "Large Value (−0.5 %)": U["U_BV"] - 0.0050 / 12,
    "Large Momentum (−0.85 %)": U["U_BM"] - 0.0085 / 12,
    "Large Quality/hohe OP (−0.4 %, ab 1963)": U["U_BQ"] - 0.0040 / 12,
    "Mega Caps: grösstes Dezil (−0.05 %)": U["U_MEGA"] - 0.0005 / 12,
    "Large Growth (−0.3 %)": U["U_BG"] - 0.0030 / 12,
    "Low Vol: Quintil tiefste Varianz (−0.3 %, ab 1963)": U["U_LOWVOL"] - 0.0030 / 12,
    "Heisse Branchen: Top 5 von 49 nach 5-J.-Rendite (−0.5 %)": hot_industries() - 0.0050 / 12,
    "Heisse Branchen: Top 5 nach 1-J.-Rendite (−0.5 %)": hot_industries(look=12) - 0.0050 / 12,
    "Verlierer-Branchen: Flop 5 nach 5-J.-Rendite (−0.5 %)": hot_industries(hot=False) - 0.0050 / 12,
    "Trendregel SMA10 US-Markt (sonst T-Bills)": sma_us(10),
    "70/30 Markt / Small Value": 0.7 * um + 0.3 * (U["U_SV"] - 0.0100 / 12),
}
subs = [("1927-1962", "1927-01", "1962-12"), ("1963-1991", "1963-01", "1991-12"), ("1992-2009", "1992-01", "2009-12"), ("2010-2026", "2010-01", "2026-09")]
rows = []
for lab, r in candC.items():
    r = r.dropna()
    b = um.reindex(r.index)
    act = r - b
    d20 = (rolling_cagr(r, 240) - rolling_cagr(b, 240)).dropna()
    row = {"Regel": lab, "Start": str(r.index[0]), "CAGR": cagr(r), "CAGR_Markt": cagr(b), "Mehrrendite": cagr(r) - cagr(b),
           "t_Stat": act.mean() / (act.std() / np.sqrt(len(act))), "MaxDD": max_dd(r)[0], "MaxDD_Markt": max_dd(b)[0],
           "R20_Fenster": len(d20), "R20_Anteil_vorn": (d20 > 0).mean(), "R20_Mittel": d20.mean(), "R20_Min": d20.min(),
           "R20_Anteil_vorn_Start_ab_1992": (d20[d20.index >= "2011-12"] > 0).mean(), "unabhaengige_20J_Fenster": len(r) / 240}
    for sl, a_, b_ in subs:
        rr, bb = r.loc[a_:b_], b.loc[a_:b_]
        row[sl] = cagr(rr) - cagr(bb) if len(rr) >= 60 else np.nan
    rows.append(row)
sc = pd.DataFrame(rows).set_index("Regel")
sc.to_csv(os.path.join(R, "sampleC_usa_1927_regeln.csv"))

# ---------------------------------------------------------------- 5) Kandidaten: Sparplan, Glidepath, Bootstrap
CAND = {
    "V1 Benchmark-nah: 100 % ACWI": {"ACWI": 1.0},
    "V2 Tilt: 80 ACWI / 20 Small Cap Value": {"ACWI": .80, "SCV": .20},
    "V2g Tilt + Gold: 72 ACWI / 18 SCV / 10 Gold": {"ACWI": .72, "SCV": .18, "GOLD": .10},
    "V3 Offensiv: 70 ACWI / 15 SCV / 7.5 Quality / 7.5 Momentum": {"ACWI": .70, "SCV": .15, "QUALITY": .075, "MOMENTUM": .075},
    "World-ETF": {"WORLD": 1.0},
    "80/20 World / CHF-Anleihen": {"WORLD": .8, "BOND_CHF": .2},
}
rows, series = [], {}
for k, w in CAND.items():
    r = fixed_mix(w, N) if len(w) > 1 else N[list(w)[0]]
    rt = fixed_mix(w, T) if len(w) > 1 else T[list(w)[0]]
    series[k] = r
    b = ETF.reindex(r.index)
    cpi = CPI.reindex(r.index)
    dd = max_dd(r)
    real = (1 + r) / (cpi / cpi.shift(1)).fillna(1) - 1
    ddr = max_dd(real)
    row = {"Portfolio": k, "CAGR": cagr(r), "CAGR_real": cagr(real), "CAGR_nach_Steuer": cagr(rt), "Vola": r.std() * np.sqrt(12),
           "MaxDD": dd[0], "MaxDD_real": ddr[0], "Monate_bis_Erholung": dd[3], "Mehrrendite_vs_ETF": cagr(r) - cagr(b),
           "schlechtestes_Kalenderjahr": ((1 + r).groupby(r.index.year).prod() - 1).min(),
           "schlechteste_10J_CAGR": rolling_cagr(r, 120).min(), "schlechteste_20J_CAGR": rolling_cagr(r, 240).min(),
           "beste_20J_CAGR": rolling_cagr(r, 240).max(), "Median_20J_CAGR": rolling_cagr(r, 240).median()}
    for yrs in (10, 20):
        pw = plan_endwealth(r, yrs * 12)
        defl = cpi.reindex(pw.index).values / cpi.shift(yrs * 12 - 1).reindex(pw.index).values
        paid = bt.START_CAP + bt.RATE * yrs * 12
        row.update({f"Plan{yrs}_eingezahlt": paid, f"Plan{yrs}_Median": pw.median(), f"Plan{yrs}_P10": pw.quantile(.1), f"Plan{yrs}_P90": pw.quantile(.9),
                    f"Plan{yrs}_Min": pw.min(), f"Plan{yrs}_Max": pw.max(), f"Plan{yrs}_real_Median": (pw / defl).median(),
                    f"Plan{yrs}_real_P10": (pw / defl).quantile(.1), f"Plan{yrs}_Anteil_unter_Einzahlung": (pw < paid).mean()})
        d = (rolling_cagr(r, yrs * 12) - rolling_cagr(b, yrs * 12)).dropna()
        row[f"R{yrs}_Anteil_vorn_vs_ETF"] = (d > 0).mean()
        row[f"R{yrs}_Min_vs_ETF"] = d.min()
    rows.append(row)
cand = pd.DataFrame(rows).set_index("Portfolio")
cand.to_csv(os.path.join(R, "kandidaten_kennzahlen_sparplan.csv"))
pd.DataFrame(series).to_csv(os.path.join(R, "kandidaten_monatsrenditen.csv"))

# Einmalanlage vs. Sparplan (20 J.): Lump Sum von 122'000 vs. gestaffelt ist nicht die Frage; hier: Einmalanlage 2'000 je Fenster
ls = {k: pd.Series(np.expm1(np.log1p(v).rolling(240).sum()).dropna() + 1) * bt.START_CAP for k, v in series.items()}
pd.DataFrame({k: v.describe(percentiles=[.1, .5, .9]) for k, v in ls.items()}).to_csv(os.path.join(R, "einmalanlage_2000chf_20J.csv"))

# Glidepath vor Entnahme 2046 (25 % des Depots): letzte k Jahre wird ein Viertel schrittweise in CHF-Anleihen/Cash umgeschichtet
def plan_glide(eq, safe, n=240, k_years=5, share=0.25):
    out = []
    ve, vs_ = eq.values, safe.values
    k = k_years * 12
    for s in range(0, len(ve) - n + 1):
        we = bt.START_CAP * (1 - bt.BUY)
        ws = 0.0
        for j in range(n):
            we += bt.RATE * (1 - bt.BUY)
            if k and j >= n - k:
                target_s = share * (j - (n - k) + 1) / k
                tot = we + ws
                move = target_s * tot - ws
                if move > 0:
                    we -= move
                    ws += move * (1 - bt.TRADE)
            we *= 1 + ve[s + j]
            ws *= 1 + vs_[s + j]
        out.append((we + ws, ws))
    return pd.DataFrame(out, columns=["total", "safe"], index=eq.index[n - 1:])


eq = series["V1 Benchmark-nah: 100 % ACWI"]
rows = []
base = plan_glide(eq, N["BOND_CHF"].reindex(eq.index), k_years=0)
for k_years, safe_name in ((0, "—"), (3, "CASH"), (5, "CASH"), (5, "BOND_CHF"), (8, "BOND_CHF")):
    g = base if k_years == 0 else plan_glide(eq, N[safe_name].reindex(eq.index), k_years=k_years)
    # Wert des Entnahmeviertels relativ zum Stand 5 Jahre vorher (Planungssicherheit)
    rel = g["total"] / base["total"]
    # schlimmster Rückgang des Gesamtdepots in den letzten 3 Jahren vor Entnahme
    rows.append({"Glidepath": f"{k_years} J. -> {safe_name}", "Endvermögen_Median": g.total.median(), "Endvermögen_P10": g.total.quantile(.1),
                 "Endvermögen_Min": g.total.min(), "rel_zu_100pct_Aktien_Median": rel.median(), "rel_P10": rel.quantile(.1), "rel_P90": rel.quantile(.9),
                 "Anteil_Fenster_besser_als_ohne": (rel > 1).mean()})
gl = pd.DataFrame(rows).set_index("Glidepath")
# Risiko des Entnahmebetrags ohne Glidepath: Verteilung der 3-Jahres-Rendite vor Entnahme
r3 = np.expm1(np.log1p(eq).rolling(36).sum()).dropna()
r5 = np.expm1(np.log1p(eq).rolling(60).sum()).dropna()
gl.loc["Info: 3-J.-Rendite Aktien P5/P10/Median", "Endvermögen_Median"] = np.nan
gl.attrs = {}
gl.to_csv(os.path.join(R, "glidepath_entnahme_2046.csv"))
risk36 = {"3J_P5": r3.quantile(.05), "3J_P10": r3.quantile(.1), "3J_Median": r3.median(), "3J_Anteil_negativ": (r3 < 0).mean(),
          "5J_P5": r5.quantile(.05), "5J_P10": r5.quantile(.1), "5J_Median": r5.median(), "5J_Anteil_negativ": (r5 < 0).mean()}

# 40-Jahres-Bootstrap (stationärer Block-Bootstrap, mittlere Blocklänge 60 Monate), REAL in CHF von heute;
# zwei Varianten: historische Verteilung und um HAIRCUT p.a. reduzierte Erwartung (Bewertungsabschlag)
rng = np.random.default_rng(42)


def boot(real_r, months=480, n_sim=5000, block=60, haircut=0.0, withdraw_at=240, wshare=0.25):
    v = np.log1p(real_r.values) - haircut / 12
    L = len(v)
    ends, mids, wds = [], [], []
    for _ in range(n_sim):
        idx = np.empty(months, dtype=int)
        i = rng.integers(L)
        for t in range(months):
            if t == 0 or rng.random() < 1 / block:
                i = rng.integers(L)
            else:
                i = (i + 1) % L
            idx[t] = i
        path = np.exp(v[idx])
        w = bt.START_CAP
        for t in range(months):
            w = (w + bt.RATE * (1 - bt.BUY)) * path[t]      # reale Sparrate konstant (Annahme: Rate wird mit Teuerung erhöht)
            if t + 1 == withdraw_at:
                mids.append(w)
                wds.append(w * wshare)
                w *= 1 - wshare
        ends.append(w)
    return np.array(mids), np.array(wds), np.array(ends)


rows = []
for k in ("V1 Benchmark-nah: 100 % ACWI", "V2 Tilt: 80 ACWI / 20 Small Cap Value", "V2g Tilt + Gold: 72 ACWI / 18 SCV / 10 Gold", "V3 Offensiv: 70 ACWI / 15 SCV / 7.5 Quality / 7.5 Momentum", "80/20 World / CHF-Anleihen"):
    r = series[k]
    cpi = CPI.reindex(r.index)
    real = ((1 + r) / (cpi / cpi.shift(1)).fillna(1) - 1)
    hist = float(np.log1p(real).mean() * 12)
    for lab, hc in (("historisch", 0.0), ("Erwartung −2.5 pp", 0.025), ("Erwartung −4 pp (schwach)", 0.04)):
        mid, wd, end = boot(real, haircut=hc)
        rows.append({"Portfolio": k, "Szenario": lab, "reale_Rendite_pa_Mittel_log": hist - hc,
                     "2046_Depot_P10": np.quantile(mid, .1), "2046_Depot_Median": np.median(mid), "2046_Depot_P90": np.quantile(mid, .9),
                     "Entnahme25_Median": np.median(wd), "2066_P10": np.quantile(end, .1), "2066_Median": np.median(end), "2066_P90": np.quantile(end, .9),
                     "2066_P5": np.quantile(end, .05), "Anteil_real_unter_Einzahlung": float(((end + wd) < bt.START_CAP + 480 * bt.RATE).mean())})
bs = pd.DataFrame(rows)
bs.to_csv(os.path.join(R, "bootstrap_40J_sparplan_real.csv"), index=False)

if __name__ == "__main__":
    c2 = cand.copy(); c2.index = [i[:22] for i in c2.index]
    print(c2.T.apply(lambda s: s.map(lambda x: round(x * 100, 1) if abs(x) < 5 else round(x))).to_string())
    b2 = bs.copy(); b2["Portfolio"] = b2.Portfolio.str[:12]
    print(b2.drop(columns=["2046_Depot_P90", "2066_P5"]).round(3).to_string())
