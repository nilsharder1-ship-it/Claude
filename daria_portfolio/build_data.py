#!/usr/bin/env python3
"""
build_data.py – baut den monatlichen Renditedatensatz (in CHF) für die Backtests.

Quellen (Rohdaten in data/, geladen mit download_data.sh):
  * Kenneth R. French Data Library (US ab 1926, International Indices/Countries ab 1975, Developed/Emerging ab 1989/90)
  * SNB-Datenportal: Wechselkurse (devkum, Monatsende), Geldmarktsätze (zimoma), Kassazinssätze Eidg. (rendoblim),
    Landesindex der Konsumentenpreise (plkopr), SPI Gesamtindex (capchstocki)
  * FRED: US-Treasury-Renditen (DGS10), T-Bill (TB3MS), CH-Langfristzins OECD (IRLTLT01CHM156N)
  * AQR: Commodities for the Long Run, Time Series Momentum
  * GitHub datasets: Goldpreis (Monatsmittel USD), Shiller S&P 500 (Dividendenrendite), Weltbank-BIP

WICHTIG – Proxies (kein Zugriff auf MSCI-Rohdaten in dieser Umgebung):
  * "WORLD" = MSCI-World-PROXY: French "Developed Markets" (ab 1990-07), davor US-Markt (CRSP) + French "International
    Index" (MSCI-basiert, ab 1975) mit rückgerechneten Kapitalisierungsgewichten (Drift mit Kursrenditen).
  * Netto-Quellensteuer wird aus Dividendenrenditen geschätzt (Annahmen unten).
Alle Renditen sind einfache Monatsrenditen (dezimal).
"""
import glob, os, re
import numpy as np
import pandas as pd
import openpyxl

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.path.join(D, "processed")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- Parser
def ff_csv(folder, block=0):
    """Liest den block-ten Monatsblock einer French-CSV (Prozent -> dezimal)."""
    f = glob.glob(os.path.join(D, "french", folder, "*"))[0]
    lines = open(f, encoding="latin-1").read().splitlines()
    blocks, cur, hdr = [], None, None
    for ln in lines:
        s = ln.strip()
        if s.startswith(","):
            hdr = [c.strip() for c in s.split(",")][1:]
            cur = []
            blocks.append((hdr, cur))
            continue
        m = re.match(r"^(\d{6})\s*,(.*)$", s)
        if m and cur is not None:
            cur.append([m.group(1)] + [x.strip() for x in m.group(2).split(",")])
        elif cur is not None and not m and len(cur) > 0:
            cur = None
    hdr, rows = [b for b in blocks if len(b[1]) > 0][block]
    df = pd.DataFrame(rows, columns=["date"] + hdr)
    df.index = pd.PeriodIndex(df.pop("date"), freq="M")
    df = df.astype(float)
    df = df.where(df > -99, np.nan) / 100.0
    return df


def ff_dat(path):
    """Erster Block (value-weighted USD) einer French-International-.Dat-Datei."""
    rows, started = [], False
    for ln in open(path, encoding="latin-1"):
        m = re.match(r"^\s*(\d{6})((\s+-?\d+\.\d+)+)\s*$", ln)
        if m:
            started = True
            rows.append([m.group(1)] + m.group(2).split())
        elif started:
            break
    cols = ["date", "Mkt", "BM_H", "BM_L", "EP_H", "EP_L", "CEP_H", "CEP_L", "YLD_H", "YLD_L", "YLD_0"]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    df.index = pd.PeriodIndex(df.pop("date"), freq="M")
    df = df.astype(float)
    return df.where(df > -99, np.nan) / 100.0


def snb(cube):
    return pd.read_csv(os.path.join(D, "snb", cube + ".csv"), sep=";", skiprows=3)


def fred(sid):
    s = pd.read_csv(os.path.join(D, "fred", sid + ".csv"), index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def par_bond_return(y, M):
    """Monatsrendite einer Par-Anleihe konstanter Laufzeit M (Jahre) aus Renditereihe y (dezimal, Monatsende)."""
    y0, y1 = y.shift(1), y
    n = M - 1.0 / 12
    y1c = y1.where(y1.abs() > 1e-6, 1e-6)
    price = y0 / y1c * (1 - (1 + y1c) ** (-n)) + (1 + y1c) ** (-n)
    return price - 1 + y0 / 12


# ---------------------------------------------------------------- FX, Cash, CPI
dk = snb("devkum")
usd = dk[(dk.D1 == "USD1")].dropna()
fx_end = usd[usd.D0 == "M1"].set_index("Date").Value.astype(float)
fx_avg = usd[usd.D0 == "M0"].set_index("Date").Value.astype(float)
fx_end.index = pd.PeriodIndex(fx_end.index, freq="M")
fx_avg.index = pd.PeriodIndex(fx_avg.index, freq="M")
fxret = fx_end / fx_end.shift(1) - 1  # CHF je USD

z = snb("zimoma").dropna()
zz = z.pivot(index="Date", columns="D0", values="Value").astype(float)
zz.index = pd.PeriodIndex(zz.index, freq="M")
chf_rate = zz["1TGT"].copy()
chf_rate.loc["1989-01":"2021-12"] = zz["3M0"].loc["1989-01":"2021-12"]
chf_rate.loc["2022-01":] = zz["SARON"].loc["2022-01":]
chf_rate = chf_rate / 100.0
cash_chf = (chf_rate.shift(1) / 12).rename("CASH_CHF")  # Satz zu Monatsbeginn

tb = fred("TB3MS")
tb.index = tb.index.to_period("M")
usd_rate = tb / 100.0
cash_usd = usd_rate.shift(1) / 12

cp = snb("plkopr").dropna()
cpi = cp[cp.D0 == "LD2010100"].set_index("Date").Value.astype(float)
cpi.index = pd.PeriodIndex(cpi.index, freq="M")

# ---------------------------------------------------------------- Aktien (USD, brutto)
us = ff_csv("F-F_Research_Data_Factors_CSV")
US = (us["Mkt-RF"] + us["RF"]).rename("US")
RF_US = us["RF"]
ind = ff_dat(os.path.join(D, "french", "F-F_International_Indices", "Ind_all.Dat"))
ind_x = ff_dat(os.path.join(D, "french", "F-F_International_Indices_Wout_Div", "Ind_all.Dat"))
dev = ff_csv("Developed_3_Factors_CSV")
DEV = dev["Mkt-RF"] + dev["RF"]
dex = ff_csv("Developed_ex_US_3_Factors_CSV")
DEX = dex["Mkt-RF"] + dex["RF"]
em = ff_csv("Emerging_5_Factors_CSV")
EM = (em["Mkt-RF"] + em["RF"]).rename("EM")

# Dividendenrenditen
sh = pd.read_csv(os.path.join(D, "misc", "sp500_shiller.csv"), parse_dates=["Date"])
sh.index = sh.Date.dt.to_period("M")
dy_us = (sh.Dividend / sh.SP500).where(sh.Dividend > 0)
dy_us = dy_us.reindex(pd.period_range("1926-01", "2026-10", freq="M")).ffill()
dy_us.loc["2023-07":] = 0.0125  # Annahme: S&P-500-Dividendenrendite 2023-26 ~1.25 %
dy_ex = ((1 + ind["Mkt"]) / (1 + ind_x["Mkt"]) - 1).rolling(12).sum()
dy_ex = dy_ex.reindex(pd.period_range("1975-01", "2026-10", freq="M")).bfill().ffill()

# US-Gewicht im Welt-Proxy -------------------------------------------------------------
# French "Developed" ist nach VOLLER Marktkapitalisierung gewichtet, MSCI seit 2001/02 nach Streubesitz (Free Float).
# Deshalb wird der Proxy als  w_US * US + (1-w_US) * EXUS  mit MSCI-ähnlichem US-Gewicht gebaut:
#   (a) 1990-07+: US-Gewicht im French-Universum aus der Identität DEV = w*US + (1-w)*DEX (rollierende 12M-Regression)
#   (b) ab 2002-06: Free-Float-Korrektur der Odds mit Faktor K, kalibriert auf das MSCI-World-Factsheet
#       vom 30.10.2026 (USA 72.77 %); 2001-11..2002-05 lineare Einführung (MSCI-Umstellung in zwei Schritten)
#   (c) 1975-01..1990-06: Rückrechnung per Kursrendite-Drift plus konstantem Netto-Emissions-Drift DELTA,
#       kalibriert auf ein US-Gewicht von W75 Anfang 1975 (ANNAHME 57 %; reiner Drift ergäbe ~43 %)
W75 = float(os.environ.get("W75", "0.57"))
MSCI_W_US_2026 = 0.7277
xx = (US - DEX).reindex(DEV.index)
yy = (DEV - DEX)
w_ff = ((xx * yy).rolling(12).sum() / (xx * xx).rolling(12).sum()).shift(-6)   # zentriert
w_ff = w_ff.clip(0.2, 0.8).bfill().ffill()
w_anchor = float(w_ff["1990-07"])
months = pd.period_range("1975-01", "1990-06", freq="M")
p_us = (US - dy_us / 12).reindex(months)
p_ex = ind_x["Mkt"].reindex(months)


def backcast(delta):
    odds = w_anchor / (1 - w_anchor)
    w_end = {}
    for m in months[::-1]:
        w_end[m] = odds / (1 + odds)
        odds = odds * (1 + p_ex[m]) / (1 + p_us[m]) * (1 + delta / 12)
    w_end = pd.Series(w_end).sort_index()
    w_b = w_end.shift(1)
    w_b.iloc[0] = odds / (1 + odds)
    return w_b


lo, hi = 0.0, 0.15
for _ in range(60):
    mid = (lo + hi) / 2
    if backcast(mid).iloc[0] < W75:
        lo = mid
    else:
        hi = mid
DELTA = 0.0 if W75 <= backcast(0.0).iloc[0] else (lo + hi) / 2
w_beg = backcast(DELTA)
K = (MSCI_W_US_2026 / (1 - MSCI_W_US_2026)) / (float(w_ff["2026-09"]) / (1 - float(w_ff["2026-09"])))
kser = pd.Series(1.0, index=DEV.index)
ramp = pd.period_range("2001-11", "2002-06", freq="M")
for i, m in enumerate(ramp):
    kser[m] = 1 + (K - 1) * (i + 1) / len(ramp)
kser.loc["2002-07":] = K
o_ff = w_ff / (1 - w_ff) * kser
w_post = o_ff / (1 + o_ff)
W_US = pd.concat([w_beg, w_post.loc["1990-07":]]).rename("W_US")
EXUS = pd.concat([ind["Mkt"].loc[:"1990-06"], DEX.loc["1990-07":]]).rename("EXUS")
# US-Komponente: grösste 30 % nach NYSE-Breakpoints (≈ Large/Mid Cap wie MSCI USA) statt CRSP-Gesamtmarkt
_me = ff_csv("Portfolios_Formed_on_ME_CSV")
US_LM = _me[[c for c in _me.columns if c.strip().lower() == "hi 30"][0]].rename("US_LM")
WORLD = (W_US * US_LM.reindex(W_US.index) + (1 - W_US) * EXUS.reindex(W_US.index)).rename("WORLD")
WORLD_FF = pd.concat([(w_beg * US.reindex(months) + (1 - w_beg) * ind["Mkt"].reindex(months)), DEV.loc["1990-07":]])

# Quellensteuer-Annahmen ------------------------------------------------------------
WHT_IDX_US, WHT_IDX_EX = 0.30, 0.17   # MSCI-"Net"-Konvention (Maximalsätze), ex-US Mittel geschätzt
WHT_ETF_US, WHT_ETF_EX = 0.15, 0.12   # irischer UCITS-ETF (DBA IE-US 15 %), ex-US geschätzt
dyu = dy_us.reindex(WORLD.index)
dye = dy_ex.reindex(WORLD.index)
dy_world = W_US * dyu + (1 - W_US) * dye
drag_idx = (W_US * dyu * WHT_IDX_US + (1 - W_US) * dye * WHT_IDX_EX) / 12
drag_etf = (W_US * dyu * WHT_ETF_US + (1 - W_US) * dye * WHT_ETF_EX) / 12
WORLD_NR = (WORLD - drag_idx).rename("WORLD_NR")          # Benchmark-Proxy "MSCI World Net"
WORLD_G = WORLD.rename("WORLD_G")                           # brutto

# ACWI-Proxy: EM-Gewicht Anker 11.2 % (MSCI-Factsheets 30.10.2026: USA 64.63 % ACWI / 72.77 % World);
# Rückrechnung per Rendite-Drift plus Emissions-/Aufnahme-Drift, kalibriert auf ANNAHME 1.5 % im Juli 1989
em_m = EM.dropna().index
em_m = em_m[em_m <= WORLD.index[-1]]


def em_back(delta):
    odds = 0.112 / 0.888
    we = {}
    for m in em_m[::-1]:
        we[m] = odds / (1 + odds)
        odds = odds * (1 + WORLD[m]) / (1 + EM[m]) / (1 + delta / 12)
    we = pd.Series(we).sort_index().shift(1)
    we.iloc[0] = odds / (1 + odds)
    return we


lo, hi = 0.0, 0.30
for _ in range(60):
    mid = (lo + hi) / 2
    if em_back(mid).iloc[0] > 0.015:
        lo = mid
    else:
        hi = mid
DELTA_EM = (lo + hi) / 2
we = em_back(DELTA_EM)
W_EM = we.reindex(WORLD.index).fillna(0.0).rename("W_EM")
EMf = EM.reindex(WORLD.index).fillna(0.0)
dy_em = 0.025  # Annahme
ACWI_G = ((1 - W_EM) * WORLD + W_EM * EMf).rename("ACWI_G")
ACWI_NR = ((1 - W_EM) * WORLD_NR + W_EM * (EMf - dy_em * 0.12 / 12)).rename("ACWI_NR")
EM_NR = (EM - dy_em * 0.12 / 12).rename("EM_NR")

# Faktor-Portfolios (long-only, Papierportfolios) -----------------------------------
d_bm = ff_csv("Developed_6_Portfolios_ME_BE-ME_CSV")
d_op = ff_csv("Developed_6_Portfolios_ME_OP_CSV")
d_mo = ff_csv("Developed_6_Portfolios_ME_Prior_12_2_CSV")
u_bm = ff_csv("6_Portfolios_2x3_CSV")
u_op = ff_csv("6_Portfolios_ME_OP_2x3_CSV")
u_mo = ff_csv("6_Portfolios_ME_Prior_12_2_CSV")


def col(df, pat):
    c = [k for k in df.columns if re.search(pat, k, re.I)]
    assert len(c) == 1, (pat, df.columns.tolist())
    return df[c[0]]


fac_dev = pd.DataFrame({
    "D_MKT": DEV,
    "D_SV": col(d_bm, r"small.*hi"), "D_BV": col(d_bm, r"big.*hi"), "D_BG": col(d_bm, r"big.*lo"),
    "D_SN": col(d_bm, r"(small|me1).*(bm2|neut)") if any(re.search(r"(bm2|neut)", k, re.I) for k in d_bm.columns) else np.nan,
    "D_SG": col(d_bm, r"small.*lo"),
    "D_BQ": col(d_op, r"big.*hi"), "D_SQ": col(d_op, r"small.*hi"),
    "D_BM": col(d_mo, r"big.*hi"), "D_SM": col(d_mo, r"small.*hi"),
})
fac_us = pd.DataFrame({
    "U_MKT": US,
    "U_SV": col(u_bm, r"small.*hi"), "U_BV": col(u_bm, r"big.*hi"), "U_BG": col(u_bm, r"big.*lo"),
    "U_SG": col(u_bm, r"small.*lo"),
    "U_BQ": col(u_op, r"big.*hi"), "U_SQ": col(u_op, r"small.*hi"),
    "U_BM": col(u_mo, r"big.*hi"), "U_SM": col(u_mo, r"small.*hi"),
})
me = ff_csv("Portfolios_Formed_on_ME_CSV")
fac_us["U_MEGA"] = col(me, r"^hi 10$")
fac_us["U_SMALL30"] = col(me, r"^lo 30$")
var = ff_csv("Portfolios_Formed_on_VAR_CSV")
fac_us["U_LOWVOL"] = col(var, r"^lo 20$")
fac_us["RF_US"] = RF_US

# Globale Faktor-Reihen ab 1975 = Welt-Proxy + Faktor-Überschussrendite gegenüber dem jeweiligen Universum.
# ab 1990-07: French Developed (Faktorportfolio minus Developed-Markt); davor: US-Faktorportfolio minus US-Markt
# (gewichtet mit US-Anteil) plus – nur für Value/SCV – internationales High-B/M-Portfolio minus intl. Markt.
wpre = w_beg


def splice(us_col, dev_col, intl_col=None):
    xs_us = (fac_us[us_col] - US).reindex(months)
    xs_in = (ind[intl_col] - ind["Mkt"]).reindex(months) if intl_col else 0.0
    pre = wpre * xs_us + (1 - wpre) * xs_in
    post = (fac_dev[dev_col] - DEV).loc["1990-07":]
    xs = pd.concat([pre, post])
    return xs


XS = pd.DataFrame({"SCV": splice("U_SV", "D_SV", "BM_H"), "VALUE": splice("U_BV", "D_BV", "BM_H"),
                   "QUALITY": splice("U_BQ", "D_BQ"), "MOMENTUM": splice("U_BM", "D_BM")})
gapm = XS.index[(XS.index >= pd.Period("1990-07")) & XS["MOMENTUM"].isna()]
for m in gapm:   # Developed-Momentum beginnt 1990-11
    XS.loc[m, "MOMENTUM"] = W_US[m] * (fac_us["U_BM"][m] - US[m])
SV = (WORLD + XS["SCV"]).rename("SCV")
BV = (WORLD + XS["VALUE"]).rename("VALUE")
BQ = (WORLD + XS["QUALITY"]).rename("QUALITY")
BM = (WORLD + XS["MOMENTUM"]).rename("MOMENTUM")

# Länder (für Equal-Country / BIP-Gewichtung), USD
cfiles = sorted(glob.glob(os.path.join(D, "french", "F-F_International_Countries", "*.Dat")))
countries = {os.path.basename(f)[:-4]: ff_dat(f)["Mkt"] for f in cfiles}
C = pd.DataFrame(countries)
C["USA"] = US
C = C.loc["1975-01":]

# Schweiz: French bis 1988, danach SPI Gesamtindex (SNB) – bereits in CHF
sp = snb("capchstocki").dropna()
spi = sp[sp.D0 == "GDR"].copy()
spi["Date"] = pd.to_datetime(spi.Date)
spi = spi.set_index("Date").Value.astype(float)
spi_m = spi.groupby(spi.index.to_period("M")).last()
spi_ret = spi_m / spi_m.shift(1) - 1
ch_usd = C["Swtzrlnd"]
ch_chf_pre = (1 + ch_usd) * (1 + fxret.reindex(ch_usd.index)) - 1
CH_EQ = pd.concat([ch_chf_pre.loc[:"1989-01"], spi_ret.loc["1989-02":"2026-10"]]).rename("CH_EQ")  # in CHF

# ---------------------------------------------------------------- Anleihen
# CHF Eidgenossen, konstante Laufzeit 8 J.: bis 1987 OECD-Langfristzins (FRED), 1988-2025-07 SNB-Kassazins 8J, danach OECD
ch_long = fred("IRLTLT01CHM156N")
ch_long.index = ch_long.index.to_period("M")
rd = snb("rendoblim").dropna().pivot(index="Date", columns="D0", values="Value").astype(float)
rd.index = pd.PeriodIndex(rd.index, freq="M")
y8 = rd["8J"]
adj = (y8 - ch_long).loc["2024-08":"2025-07"].mean()  # Niveau-Anschluss 8J vs. OECD-10J
y_ch = pd.concat([ch_long.loc[:"1987-12"], y8.loc["1988-01":"2025-07"], (ch_long + adj).loc["2025-08":]]) / 100.0
BOND_CHF = par_bond_return(y_ch, 8.0).rename("BOND_CHF")
# US-Treasury 10 J. (Monatsende aus Tagesdaten), lokal in USD und gehedgt in CHF
d10 = fred("DGS10")
y_us = d10.groupby(d10.index.to_period("M")).last() / 100.0
UST_USD = par_bond_return(y_us, 10.0)
hedge_carry = (chf_rate.shift(1) - usd_rate.shift(1)) / 12
BOND_GLB_H = (UST_USD + hedge_carry.reindex(UST_USD.index)).rename("BOND_GLB_H")  # Proxy "globale Staatsanleihen CHF-gehedgt"
# langlaufende CHF-Anleihe (20 J.) für All Weather/Permanent Portfolio: gleiche Renditereihe, Laufzeit 20 J. (Näherung)
BOND_CHF_L = par_bond_return(y_ch + 0.002, 20.0).rename("BOND_CHF_L")

# ---------------------------------------------------------------- Gold, Rohstoffe, Trend
g = pd.read_csv(os.path.join(D, "misc", "gold_monthly.csv"))
gold_usd = pd.Series(g.Price.values, index=pd.PeriodIndex(g.Date, freq="M")).astype(float)
gold_chf = gold_usd * fx_avg.reindex(gold_usd.index)   # Monatsmittel × Monatsmittelkurs
GOLD = (gold_chf / gold_chf.shift(1) - 1).rename("GOLD")  # ACHTUNG: Monatsmittel -> Vola unterschätzt

ws = openpyxl.load_workbook(os.path.join(D, "aqr", "Commodities-for-the-Long-Run-Index-Level-Data-Monthly.xlsx"),
                            read_only=True, data_only=True)["Commodities for the Long Run"]
rows = [r for r in ws.iter_rows(values_only=True) if r[0] is not None and isinstance(r[1], (int, float))]
cm = pd.DataFrame([(pd.Timestamp(r[0]).to_period("M"), r[1], r[2], r[3]) for r in rows],
                  columns=["m", "xs", "xs_spot", "carry"]).set_index("m")
COM_USD = (cm["xs"] + cash_usd.reindex(cm.index)).reindex(pd.period_range("1975-01", "2026-10", freq="M"))
COM_USD = COM_USD.fillna(cash_usd)  # Datenlücke ab 2025-06: Überschussrendite = 0 gesetzt (gekennzeichnet)

ws = openpyxl.load_workbook(os.path.join(D, "aqr", "Time-Series-Momentum-Factors-Monthly.xlsx"),
                            read_only=True, data_only=True)["TSMOM Factors"]
rows = [r for r in ws.iter_rows(values_only=True) if r[0] is not None and hasattr(r[0], "year")]
TS = pd.Series({pd.Timestamp(r[0]).to_period("M"): r[1] for r in rows}).astype(float)
TREND = (TS + cash_chf.reindex(TS.index)).rename("TREND")   # Überschussrendite + CHF-Cash (≈ CHF-gehedgt), vor Kosten


def to_chf(r_usd):
    return (1 + r_usd) * (1 + fxret.reindex(r_usd.index)) - 1


# ---------------------------------------------------------------- Ausgabe
A = pd.DataFrame({
    "WORLD_G": to_chf(WORLD_G), "WORLD_NR": to_chf(WORLD_NR), "WORLD_FF_G": to_chf(WORLD_FF), "ACWI_G": to_chf(ACWI_G), "ACWI_NR": to_chf(ACWI_NR),
    "US": to_chf(US_LM), "US_ALLCAP": to_chf(US), "EXUS": to_chf(EXUS), "EM": to_chf(EM), "CH_EQ": CH_EQ,
    "SCV": to_chf(SV), "VALUE": to_chf(BV), "QUALITY": to_chf(BQ), "MOMENTUM": to_chf(BM),
    "BOND_CHF": BOND_CHF, "BOND_CHF_L": BOND_CHF_L, "BOND_GLB_H": BOND_GLB_H, "CASH_CHF": cash_chf,
    "GOLD": GOLD, "COM": to_chf(COM_USD), "TREND": TREND,
})
A = A.loc["1975-01":"2026-09"]
aux = pd.DataFrame({"W_US": W_US, "W_EM": W_EM, "DY_WORLD": dy_world, "DY_US": dyu, "DY_EXUS": dye,
                    "DRAG_IDX": drag_idx * 12, "DRAG_ETF": drag_etf * 12, "FX_CHF_USD": fx_end, "CPI_CH": cpi,
                    "Y_CH": y_ch, "Y_US": y_us, "CHF_RATE": chf_rate, "USD_RATE": usd_rate}).loc["1975-01":"2026-09"]
A.to_csv(os.path.join(OUT, "returns_chf_global_1975.csv"))
aux.to_csv(os.path.join(OUT, "aux_series.csv"))
fd = fac_dev.apply(to_chf).loc["1990-07":"2026-09"]
fd.to_csv(os.path.join(OUT, "returns_chf_developed_factors_1990.csv"))
fac_us.loc["1926-07":"2026-09"].to_csv(os.path.join(OUT, "returns_usd_us_factors_1926.csv"))
Cc = C.apply(to_chf)
Cc.to_csv(os.path.join(OUT, "returns_chf_countries_1975.csv"))
ind49 = ff_csv("49_Industry_Portfolios_CSV")
ind49.to_csv(os.path.join(OUT, "returns_usd_us_49industries.csv"))

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print("DELTA", round(DELTA, 4), "K", round(K, 3), "DELTA_EM", round(DELTA_EM, 4))
    print("US-Gewicht:", {m: round(float(W_US[m]), 3) for m in ("1975-01", "1980-01", "1985-01", "1988-12", "1990-07", "1995-01", "2000-03", "2002-07", "2007-12", "2010-12", "2015-12", "2020-12", "2026-09")})
    print("EM-Gewicht:", {m: round(float(W_EM[m]), 3) for m in ("1989-07", "1995-01", "2000-01", "2007-10", "2010-12", "2015-12", "2020-12", "2026-09")})
    print("Div.rendite World 1980/2000/2026:", [round(float(dy_world[m]), 4) for m in ("1980-01", "2000-01", "2026-09")],
          "Drag idx/etf 2026:", round(float(drag_idx["2026-09"] * 12), 4), round(float(drag_etf["2026-09"] * 12), 4))
    n = A.notna().sum()
    ann = (1 + A).prod() ** (12 / n) - 1
    vol = A.std() * np.sqrt(12)
    print(pd.DataFrame({"start": A.apply(lambda s: s.first_valid_index()), "n": n, "CAGR_CHF": ann.round(4), "vol": vol.round(4)}))
    usd = pd.DataFrame({"WORLD_G": WORLD_G, "WORLD_NR": WORLD_NR, "US": US_LM})
    for a, b in (("1975-01", "2026-09"), ("1987-01", "2026-09"), ("2016-10", "2026-09"), ("2021-10", "2026-09")):
        s = usd.loc[a:b]
        print("USD CAGR", a, b, ((1 + s).prod() ** (12 / len(s)) - 1).round(4).to_dict())
    yr = (1 + usd["WORLD_NR"]).groupby(usd.index.year).prod() - 1
    print("WORLD_NR USD Kalenderjahre 1975-1990:", yr.loc[1975:1990].round(3).tolist())
    print("WORLD_NR USD Kalenderjahre 2015-2025:", yr.loc[2015:2025].round(3).tolist())
