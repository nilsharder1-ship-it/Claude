#!/usr/bin/env python3
"""household.py – Haushaltssicht: KI-/Halbleiter-lastiges Elterndepot (Proxy) kombiniert mit Darias Varianten.
Proxy Elterndepot = 70 % 'Chips' + 15 % 'Softw' + 15 % 'Hardw' (French 49 Industry Portfolios, US, in CHF umgerechnet).
Das ist KEINE Nachbildung der Einzeltitel, sondern ein Branchen-Proxy ohne Titelauswahl-Wissen."""
import os
import numpy as np
import pandas as pd
import backtest as bt
from backtest import N, X, cagr, max_dd, fixed_mix

I49 = pd.read_csv(os.path.join(bt.P, "returns_usd_us_49industries.csv"), index_col=0)
I49.index = pd.PeriodIndex(I49.index, freq="M")
I49.columns = [c.strip() for c in I49.columns]
fx = X["FX_CHF_USD"]
fxr = fx / fx.shift(1) - 1
tech_usd = 0.70 * I49["Chips"] + 0.15 * I49["Softw"] + 0.15 * I49["Hardw"]
TECH = ((1 + tech_usd.reindex(N.index)) * (1 + fxr.reindex(N.index)) - 1).rename("TECH")
src = N.copy()
src["TECH"] = TECH
src = src.loc["1975-02":]
V = {
    "V1 100 % ACWI": {"ACWI": 1.0},
    "V1 + 20 % KI/Tech-Satellit": {"ACWI": .8, "TECH": .2},
    "V2 80 ACWI / 20 SCV": {"ACWI": .8, "SCV": .2},
    "V2g 72 ACWI / 18 SCV / 10 Gold": {"ACWI": .72, "SCV": .18, "GOLD": .10},
    "V3 70 ACWI / 15 SCV / 7.5 Q / 7.5 Mom": {"ACWI": .70, "SCV": .15, "QUALITY": .075, "MOMENTUM": .075},
}
ser = {k: (fixed_mix(w, src) if len(w) > 1 else src[list(w)[0]]) for k, w in V.items()}
ep = {"Dotcom 2000-03..2002-09": ("2000-03", "2002-09"), "Finanzkrise 2007-11..2009-02": ("2007-11", "2009-02"), "2022": ("2022-01", "2022-12"),
      "Nifty-Fifty-Ende/Tech 1983-07..1984-07": ("1983-07", "1984-07")}
rows = []
base = {"KI/Halbleiter-Proxy (Elterndepot)": src["TECH"], "World-ETF": src["WORLD"], "Small Cap Value": src["SCV"], "Quality": src["QUALITY"],
        "Gold": src["GOLD"], "CHF-Anleihen": src["BOND_CHF"]}
for k, r in {**base, **ser}.items():
    row = {"Reihe": k, "CAGR": cagr(r), "Vola": r.std() * np.sqrt(12), "MaxDD": max_dd(r)[0], "Korr_zu_Tech": r.corr(src["TECH"]),
           "Korr_Überschuss_zu_Tech_Überschuss": (r - src["WORLD"]).corr(src["TECH"] - src["WORLD"]) if k not in ("World-ETF",) else np.nan,
           "Beta_zu_Tech": np.cov(r, src["TECH"])[0, 1] / src["TECH"].var()}
    for e, (a, b) in ep.items():
        row[e] = (1 + r.loc[a:b]).prod() - 1
    rows.append(row)
t1 = pd.DataFrame(rows).set_index("Reihe")
t1.to_csv(os.path.join(bt.R, "haushalt_bausteine_und_episoden.csv"))
rows = []
for wf in (0.5, 0.3):
    for k, r in ser.items():
        df = pd.DataFrame({"T": src["TECH"], "D": r}).dropna()
        h = fixed_mix({"T": wf, "D": 1 - wf}, df)
        row = {"Elterndepot_Anteil": wf, "Daria_Variante": k, "Haushalt_CAGR": cagr(h), "Haushalt_Vola": h.std() * np.sqrt(12), "Haushalt_MaxDD": max_dd(h)[0],
               "Tech_Anteil_grob": wf * 0.85 + (1 - wf) * (0.30 * V[k].get("ACWI", 0) + 1.0 * V[k].get("TECH", 0) + 0.08 * V[k].get("SCV", 0) + 0.3 * V[k].get("QUALITY", 0) + 0.3 * V[k].get("MOMENTUM", 0))}
        for e, (a, b) in ep.items():
            row[e] = (1 + h.loc[a:b]).prod() - 1
        rows.append(row)
t2 = pd.DataFrame(rows)
t2.to_csv(os.path.join(bt.R, "haushalt_kombinationen.csv"), index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = t1.copy(); t.index = [i[:36] for i in t.index]
    print((t * 100).round(1).assign(Korr_zu_Tech=t1.Korr_zu_Tech.round(2).values, Beta_zu_Tech=t1.Beta_zu_Tech.round(2).values, Korr_Überschuss_zu_Tech_Überschuss=t1["Korr_Überschuss_zu_Tech_Überschuss"].round(2).values).to_string())
    u = t2.copy(); u["Daria_Variante"] = u.Daria_Variante.str[:30]
    num = u.columns[2:]
    u[num] = (u[num] * 100).round(1)
    print(u.to_string())
