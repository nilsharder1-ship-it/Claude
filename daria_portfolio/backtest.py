#!/usr/bin/env python3
"""
backtest.py – Backtests der Allokationsmodelle in CHF (nach Kosten), rollierende 10-/20-Jahres-Fenster,
Sparplan-Simulation, Out-of-Sample-Split. Eingabe: data/processed/*.csv (aus build_data.py).

Annahmen (alle in ASSUMPTIONS dokumentiert und als CSV exportiert):
  * Kosten p.a. je Baustein: TER + Implementierungsabschlag (Papierportfolio -> investierbares Produkt)
  * Quellensteuer-Leakage irischer ETFs: 15 % auf US-Dividenden, 12 % auf übrige (in build_data geschätzt)
  * Handel: 0.10 % je umgeschichtetem Franken (Spread + Kommission IBKR, keine Stempelabgabe bei Auslandbroker)
  * Sparplan: 0.30 % Kaufkosten auf Einzahlungen (CHF 1.50 Mindestkommission auf CHF 500)
  * CH-Einkommenssteuer (den Eltern zugerechnet): Grenzsteuersatz TAU auf Dividenden/Zinsen; Kursgewinne steuerfrei
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(BASE, "data", "processed")
R = os.path.join(BASE, "results")
os.makedirs(R, exist_ok=True)

A = pd.read_csv(os.path.join(P, "returns_chf_global_1975.csv"), index_col=0)
A.index = pd.PeriodIndex(A.index, freq="M")
X = pd.read_csv(os.path.join(P, "aux_series.csv"), index_col=0)
X.index = pd.PeriodIndex(X.index, freq="M")
CN = pd.read_csv(os.path.join(P, "returns_chf_countries_1975.csv"), index_col=0)
CN.index = pd.PeriodIndex(CN.index, freq="M")

TAU = float(os.environ.get("TAU", "0.30"))      # Grenzsteuersatz Eltern (Annahme)
TRADE = 0.0010                                   # Kosten je umgeschichtetem CHF
BUY = 0.0030                                     # Kaufkosten Sparplan
START_CAP, RATE = 2000.0, 500.0

# ------------------------------------------------------------------ Kosten je Baustein (p.a.)
dyw, dyu, dye = X["DY_WORLD"], X["DY_US"], X["DY_EXUS"]
leak_w = X["DRAG_ETF"]
ASSUMPTIONS = {
    # name: (Rohreihe, TER, Implementierungsabschlag, Leakage-Reihe p.a., steuerbarer Ertrag p.a. (Reihe))
    "WORLD": ("WORLD_G", 0.0010, 0.0, leak_w, dyw * 0.87),
    "ACWI": ("ACWI_G", 0.0012, 0.0, leak_w, dyw * 0.87),
    "US": ("US", 0.0007, 0.0, dyu * 0.15, dyu * 0.85),
    "EXUS": ("EXUS", 0.0015, 0.0, dye * 0.12, dye * 0.88),
    "EM": ("EM", 0.0018, 0.0, 0.025 * 0.12, 0.025 * 0.88),
    "CH_EQ": ("CH_EQ", 0.0010, 0.0, 0.0, 0.027),
    "SCV": ("SCV", 0.0039, 0.0060, leak_w, dyw * 0.87 * 1.0),
    "VALUE": ("VALUE", 0.0025, 0.0025, leak_w, dyw * 0.87 * 1.4),
    "QUALITY": ("QUALITY", 0.0025, 0.0015, leak_w, dyw * 0.87 * 0.9),
    "MOMENTUM": ("MOMENTUM", 0.0025, 0.0060, leak_w, dyw * 0.87 * 0.8),
    "BOND_CHF": ("BOND_CHF", 0.0015, 0.0, 0.0, X["Y_CH"].clip(lower=0)),
    "BOND_CHF_L": ("BOND_CHF_L", 0.0015, 0.0, 0.0, X["Y_CH"].clip(lower=0)),
    "BOND_GLB_H": ("BOND_GLB_H", 0.0010, 0.0015, 0.0, X["Y_US"].clip(lower=0)),   # Coupon steuerbar, Hedge-Verlust nicht abziehbar
    "CASH": ("CASH_CHF", 0.0, 0.0, 0.0, X["CHF_RATE"].shift(1).clip(lower=0)),
    "GOLD": ("GOLD", 0.0020, 0.0, 0.0, 0.0),
    "COM": ("COM", 0.0035, 0.0030, 0.0, 0.0),
    "TREND": ("TREND", 0.0, 0.0300, 0.0, 0.0),   # Gebühren + Handelskosten Managed Futures (AQR-Reihe ist brutto)
}
N = pd.DataFrame(index=A.index)      # netto nach Produktkosten, vor persönlicher Steuer
T = pd.DataFrame(index=A.index)      # zusätzlich nach CH-Einkommenssteuer auf Erträge
for k, (raw, ter, impl, leak, inc) in ASSUMPTIONS.items():
    lk = leak.reindex(A.index).ffill() if isinstance(leak, pd.Series) else leak
    ic = inc.reindex(A.index).ffill() if isinstance(inc, pd.Series) else inc
    N[k] = A[raw] - (ter + impl + lk) / 12
    T[k] = N[k] - TAU * ic / 12
BM = A["WORLD_NR"].rename("MSCI World NR (Proxy, Index)")
BM2 = A["ACWI_NR"]
CASH = A["CASH_CHF"]
CPI = X["CPI_CH"]


# ------------------------------------------------------------------ Portfolio-Mechanik
def fixed_mix(weights, src, rebal="A"):
    """Fixe Zielgewichte, Rebalancing jährlich (Dezember) oder monatlich; Handelskosten auf Umsatz."""
    cols = list(weights)
    w0 = np.array([weights[c] for c in cols], float)
    r = src[cols]
    valid = r.dropna().index
    out, w = {}, w0.copy()
    for m in valid:
        rv = r.loc[m].values
        g = w * (1 + rv)
        ret = g.sum() - 1
        w = g / g.sum()
        if rebal == "M" or m.month == 12:
            turn = np.abs(w - w0).sum() / 2
            ret -= turn * 2 * TRADE
            w = w0.copy()
        out[m] = ret
    return pd.Series(out)


def sma_timing(asset, src, n=10, alt="CASH"):
    idx = (1 + src[asset]).cumprod()
    sig = (idx > idx.rolling(n).mean()).shift(1)
    sig = sig.where(idx.rolling(n).mean().shift(1).notna())
    ret = pd.Series(np.where(sig.fillna(False), src[asset], src[alt]), index=src.index)
    sw = sig.astype(float).diff().abs().fillna(0)
    ret = ret - sw * TRADE
    return ret[sig.notna()]


def gtaa(assets, src, n=10):
    parts = [sma_timing(a, src, n) for a in assets]
    return pd.concat(parts, axis=1).dropna().mean(axis=1)


def dual_momentum(src, a="US", b="EXUS", safe="BOND_CHF", look=12):
    idx = (1 + src[list(dict.fromkeys([a, b, "CASH"]))]).cumprod()
    mom = idx / idx.shift(look) - 1
    out, prev = {}, None
    for i in range(look, len(src) - 1):
        m, nxt = src.index[i], src.index[i + 1]
        best = a if mom[a].iloc[i] >= mom[b].iloc[i] else b
        pick = best if mom[best].iloc[i] > mom["CASH"].iloc[i] else safe
        ret = src[pick].loc[nxt]
        if prev is not None and pick != prev:
            ret -= 2 * TRADE
        out[nxt] = ret
        prev = pick
    return pd.Series(out)


def risk_parity(assets, src, look=36):
    r = src[assets].dropna()
    vol = r.rolling(look).std().shift(1)
    w = (1 / vol).div((1 / vol).sum(axis=1), axis=0)
    ret = (w * r).sum(axis=1)[vol.notna().all(axis=1)]
    turn = w.diff().abs().sum(axis=1).reindex(ret.index).fillna(0)
    return ret - turn * TRADE


def glide(src, eq="WORLD", safe="BOND_CHF", years=5, horizon=240, final_safe=0.25):
    """Für Fensteranalyse: Gewichtspfad Aktienquote 100 % -> (1-final_safe) linear über die letzten `years` Jahre."""
    w = np.ones(horizon)
    k = years * 12
    w[-k:] = np.linspace(1.0, 1 - final_safe, k)
    return w


# ------------------------------------------------------------------ Strategien (Sample A: global ab 1975)
def build(src):
    S = {}
    S["World-ETF (100 % Aktien Industrieländer)"] = src["WORLD"]
    S["ACWI-ETF (World + EM)"] = src["ACWI"]
    S["90/10 World / CHF-Anleihen"] = fixed_mix({"WORLD": .9, "BOND_CHF": .1}, src)
    S["80/20 World / CHF-Anleihen"] = fixed_mix({"WORLD": .8, "BOND_CHF": .2}, src)
    S["60/40 World / CHF-Anleihen"] = fixed_mix({"WORLD": .6, "BOND_CHF": .4}, src)
    S["80/20 World / Weltanleihen CHF-hedged"] = fixed_mix({"WORLD": .8, "BOND_GLB_H": .2}, src)
    S["90/10 World / Gold"] = fixed_mix({"WORLD": .9, "GOLD": .1}, src)
    S["80/10/10 World / CHF-Anl. / Gold"] = fixed_mix({"WORLD": .8, "BOND_CHF": .1, "GOLD": .1}, src)
    S["Globales Marktportfolio (Proxy 50/48/2)"] = fixed_mix({"ACWI": .50, "BOND_GLB_H": .24, "BOND_CHF": .24, "COM": .02}, src)
    S["All Weather (30/40/15/7.5/7.5)"] = fixed_mix({"WORLD": .30, "BOND_CHF_L": .40, "BOND_CHF": .15, "GOLD": .075, "COM": .075}, src)
    S["Permanent Portfolio (4×25)"] = fixed_mix({"WORLD": .25, "BOND_CHF_L": .25, "CASH": .25, "GOLD": .25}, src)
    S["Golden Butterfly (5×20)"] = fixed_mix({"WORLD": .20, "SCV": .20, "BOND_CHF_L": .20, "CASH": .20, "GOLD": .20}, src)
    S["Risk Parity (inverse Vola, ungehebelt)"] = risk_parity(["WORLD", "BOND_CHF", "BOND_GLB_H", "GOLD", "COM"], src)
    S["70/30 World / Small Cap Value"] = fixed_mix({"WORLD": .7, "SCV": .3}, src)
    S["Multi-Faktor (50 World + 4×12.5 Faktoren)"] = fixed_mix({"WORLD": .5, "SCV": .125, "VALUE": .125, "QUALITY": .125, "MOMENTUM": .125}, src)
    S["Value + Momentum 50/50"] = fixed_mix({"VALUE": .5, "MOMENTUM": .5}, src)
    S["Quality 100 % (Large, hohe Profitabilität)"] = src["QUALITY"]
    S["Value 100 % (Large Value)"] = src["VALUE"]
    S["Momentum 100 % (Large)"] = src["MOMENTUM"]
    S["Small Cap Value 100 %"] = src["SCV"]
    S["50/50 USA / Welt ex USA"] = fixed_mix({"US": .5, "EXUS": .5}, src)
    S["80/20 World / Schweiz (Home Bias)"] = fixed_mix({"WORLD": .8, "CH_EQ": .2}, src)
    S["80/20 World / Emerging Markets (ab 1989)"] = fixed_mix({"WORLD": .8, "EM": .2}, src)
    S["Trendfolge World (10-Monats-SMA, sonst Cash)"] = sma_timing("WORLD", src)
    S["GTAA 5 (US, exUS, CHF-Anl., Gold, Rohst.; SMA10)"] = gtaa(["US", "EXUS", "BOND_CHF", "GOLD", "COM"], src)
    S["Dual Momentum (US/exUS/CHF-Anl., 12M)"] = dual_momentum(src)
    S["80/20 World / Managed Futures (ab 1985)"] = fixed_mix({"WORLD": .8, "TREND": .2}, src)
    S["Core-Satellite A (75 World, 10 SCV, 5 CH, 5 Gold, 5 Quality)"] = fixed_mix({"WORLD": .75, "SCV": .10, "CH_EQ": .05, "GOLD": .05, "QUALITY": .05}, src)
    S["Tilt B (70 World, 20 SCV, 10 Gold)"] = fixed_mix({"WORLD": .70, "SCV": .20, "GOLD": .10}, src)
    return S


def countries_models():
    """Equal-Country und BIP-Gewichtung (Länderindizes French/MSCI-basiert, brutto, 1975-2025)."""
    gdp = pd.read_csv(os.path.join(BASE, "data", "misc", "gdp.csv"))
    name = {"Austria": "AUT", "Austrlia": "AUS", "Belgium": "BEL", "Canada": "CAN", "Denmark": "DNK", "Finland": "FIN",
            "France": "FRA", "Germany": "DEU", "HongKong": "HKG", "Ireland": "IRL", "Italy": "ITA", "Japan": "JPN",
            "Malaysia": "MYS", "Nethrlnd": "NLD", "NewZland": "NZL", "Norway": "NOR", "Singapor": "SGP", "Spain": "ESP",
            "Sweden": "SWE", "Swtzrlnd": "CHE", "UK": "GBR", "USA": "USA"}
    g = gdp[gdp["Country Code"].isin(name.values())].pivot(index="Year", columns="Country Code", values="Value")
    cost = (X["DRAG_ETF"].reindex(CN.index).ffill() + 0.0030) / 12
    r = CN.sub(cost, axis=0)
    r = r.loc[:"2025-12"]
    eq, gw = {}, {}
    w_e = w_g = None
    for m in r.index:
        row = r.loc[m]
        avail = row.dropna().index
        if w_e is None or m.month == 1:
            w_e = pd.Series(1 / len(avail), index=avail)
            yr = min(m.year - 2, int(g.index.max()))
            gg = g.loc[yr, [name[c] for c in avail]].astype(float)
            gg.index = avail
            gg = gg.fillna(0)
            w_g = gg / gg.sum()
        for store, w in ((eq, w_e), (gw, w_g)):
            ww = w.reindex(avail).fillna(0)
            ww = ww / ww.sum()
            store[m] = float((ww * row[avail]).sum())
        w_e = (w_e.reindex(avail).fillna(0) * (1 + row[avail])); w_e /= w_e.sum()
        w_g = (w_g.reindex(avail).fillna(0) * (1 + row[avail])); w_g /= w_g.sum()
    return {"Equal Country Weight (22 Länder, bis 2025)": pd.Series(eq), "BIP-gewichtet (22 Länder, bis 2025)": pd.Series(gw)}


# ------------------------------------------------------------------ Kennzahlen
def cagr(r):
    return (1 + r).prod() ** (12 / len(r)) - 1


def max_dd(r):
    idx = (1 + r).cumprod()
    peak = idx.cummax()
    dd = idx / peak - 1
    trough = dd.idxmin()
    pk = idx.loc[:trough].idxmax()
    after = idx.loc[trough:]
    rec = after[after >= idx.loc[pk]]
    dur = (rec.index[0] - pk).n if len(rec) else np.nan       # Monate Hoch -> neues Hoch
    und = (dd < 0).astype(int)
    longest = int((und.groupby((und == 0).cumsum()).cumsum()).max())
    return dd.min(), pk, trough, dur, longest


def rolling_cagr(r, n):
    lr = np.log1p(r)
    return np.expm1(lr.rolling(n).sum() * 12 / n).dropna()


def plan_endwealth(r, n):
    """Endvermögen Sparplan je Fenster (Start START_CAP, monatlich RATE zu Monatsbeginn, Kaufkosten BUY)."""
    v = r.values
    out = []
    for s in range(0, len(v) - n + 1):
        w = START_CAP * (1 - BUY)
        for x in v[s:s + n]:
            w = (w + RATE * (1 - BUY)) * (1 + x)
        out.append(w)
    return pd.Series(out, index=r.index[n - 1:])


def metrics(name, r, bm=BM):
    r = r.dropna()
    b = bm.reindex(r.index)
    c = CASH.reindex(r.index)
    n = len(r)
    infl = (CPI.reindex(r.index).iloc[-1] / CPI.reindex(r.index).iloc[0]) ** (12 / (n - 1)) - 1
    ex = r - c
    dd, pk, tr, dur, longest = max_dd(r)
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(12)
    act = r - b
    te = act.std() * np.sqrt(12)
    row = {"Strategie": name, "Start": str(r.index[0]), "Ende": str(r.index[-1]), "Monate": n,
           "CAGR_nom": cagr(r), "CAGR_real": (1 + cagr(r)) / (1 + infl) - 1, "Vola": r.std() * np.sqrt(12),
           "MaxDD": dd, "DD_Hoch": str(pk), "DD_Tief": str(tr), "Monate_bis_Erholung": dur, "Laengste_Unterwasserphase_M": longest,
           "Sharpe": ex.mean() * 12 / (r.std() * np.sqrt(12)), "Sortino": ex.mean() * 12 / down, "Calmar": cagr(r) / abs(dd),
           "CAGR_BM_gleicher_Zeitraum": cagr(b), "Mehrrendite_pa": cagr(r) - cagr(b),
           "TrackingError": te, "InfoRatio": (act.mean() * 12 / te) if te > 1e-9 else np.nan,
           "t_Stat_Mehrrendite": (act.mean() / (act.std() / np.sqrt(n))) if te > 1e-9 else np.nan}
    for yrs in (20, 10):
        k = yrs * 12
        if n >= k + 12:
            d = (rolling_cagr(r, k) - rolling_cagr(b, k)).dropna()
            row.update({f"R{yrs}_Fenster": len(d), f"R{yrs}_Anteil_vorn": (d > 0).mean(), f"R{yrs}_Mittel": d.mean(),
                        f"R{yrs}_Min": d.min(), f"R{yrs}_Max": d.max(),
                        f"R{yrs}_Anteil_vorn_Ende_bis_1999": (d[d.index <= "1999-12"] > 0).mean() if (d.index <= "1999-12").any() else np.nan,
                        f"R{yrs}_Anteil_vorn_Start_ab_2000": (d[d.index >= pd.Period("2000-01") + k - 1] > 0).mean() if (d.index >= pd.Period("2000-01") + k - 1).any() else np.nan})
            pw, pb = plan_endwealth(r, k), plan_endwealth(b, k)
            row.update({f"Plan{yrs}_Median": pw.median(), f"Plan{yrs}_P10": pw.quantile(.1), f"Plan{yrs}_P90": pw.quantile(.9),
                        f"Plan{yrs}_Min": pw.min(), f"Plan{yrs}_Anteil_vorn": (pw > pb.reindex(pw.index)).mean()})
    for lab, a_, b_ in (("1975-1999", "1975-01", "1999-12"), ("2000-2026", "2000-01", "2026-12"), ("2010-2026", "2010-01", "2026-12")):
        rr, bb = r.loc[a_:b_], b.loc[a_:b_]
        if len(rr) >= 60:
            row[f"Mehrrendite_{lab}"] = cagr(rr) - cagr(bb)
            row[f"CAGR_{lab}"] = cagr(rr)
    return row


def run(src, tag, extra=None):
    S = build(src)
    if extra:
        S.update(extra)
    rows = [metrics("MSCI World NR (Proxy, Index ohne Kosten)", BM), metrics("MSCI ACWI NR (Proxy, Index ohne Kosten)", BM2)]
    rows += [metrics(k, v) for k, v in S.items()]
    df = pd.DataFrame(rows).set_index("Strategie")
    df.to_csv(os.path.join(R, f"backtest_global_{tag}.csv"))
    ser = pd.DataFrame(S)
    ser.insert(0, "MSCI World NR (Proxy)", BM)
    ser.insert(1, "MSCI ACWI NR (Proxy)", BM2)
    ser.to_csv(os.path.join(R, f"monatsrenditen_strategien_{tag}.csv"))
    return df, ser


if __name__ == "__main__":
    pd.set_option("display.width", 260, "display.max_rows", 200, "display.max_colwidth", 60)
    cm = countries_models()
    df, ser = run(N, "nach_kosten", cm)
    dft, sert = run(T, f"nach_kosten_und_steuern_tau{int(TAU*100)}", None)
    df["CAGR_nach_Steuer"] = dft["CAGR_nom"].reindex(df.index)
    df["Mehrrendite_nach_Steuer_vs_WorldETF"] = df["CAGR_nach_Steuer"] - dft.loc["World-ETF (100 % Aktien Industrieländer)", "CAGR_nom"]
    df.to_csv(os.path.join(R, "backtest_global_nach_kosten.csv"))
    pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in ASSUMPTIONS.items()], columns=["Baustein", "Rohreihe", "TER", "Implementierungsabschlag"]).to_csv(os.path.join(R, "annahmen_kosten.csv"), index=False)
    # rollierende Mehrrenditen exportieren
    roll20 = pd.DataFrame({k: rolling_cagr(ser[k].dropna(), 240) - rolling_cagr(BM.reindex(ser[k].dropna().index), 240) for k in ser.columns[2:]})
    roll20.to_csv(os.path.join(R, "rollierend_20J_mehrrendite_vs_world.csv"))
    roll10 = pd.DataFrame({k: rolling_cagr(ser[k].dropna(), 120) - rolling_cagr(BM.reindex(ser[k].dropna().index), 120) for k in ser.columns[2:]})
    roll10.to_csv(os.path.join(R, "rollierend_10J_mehrrendite_vs_world.csv"))
    f = lambda x: f"{x*100:.1f}" if pd.notna(x) else ""
    show = df[["Start", "CAGR_nom", "CAGR_real", "Vola", "MaxDD", "Monate_bis_Erholung", "Sharpe", "Mehrrendite_pa", "InfoRatio", "t_Stat_Mehrrendite",
               "R20_Anteil_vorn", "R20_Mittel", "R20_Min", "R20_Anteil_vorn_Start_ab_2000", "R10_Anteil_vorn", "Mehrrendite_1975-1999", "Mehrrendite_2000-2026", "CAGR_nach_Steuer"]].copy()
    for c in show.columns:
        if c not in ("Start", "Monate_bis_Erholung", "Sharpe", "InfoRatio", "t_Stat_Mehrrendite"):
            show[c] = show[c].map(f)
    show[["Sharpe", "InfoRatio", "t_Stat_Mehrrendite"]] = show[["Sharpe", "InfoRatio", "t_Stat_Mehrrendite"]].round(2)
    show.columns = ["Start", "CAGR", "real", "Vol", "MaxDD", "Erh.M", "Sharpe", "+pa", "IR", "t", "R20%", "R20Ø", "R20min", "R20%≥2000", "R10%", "+75-99", "+00-26", "CAGR n.St."]
    show.index = [i[:44] for i in show.index]
    print(show.to_string())
    print(df[["Plan20_Median", "Plan20_P10", "Plan20_P90", "Plan20_Min", "Plan20_Anteil_vorn"]].round(0).head(12).to_string())
