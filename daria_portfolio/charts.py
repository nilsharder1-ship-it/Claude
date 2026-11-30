#!/usr/bin/env python3
"""charts.py – Grafiken zu den Backtests (PNG in charts/). Eingabe: results/*.csv."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

B = os.path.dirname(os.path.abspath(__file__))
R, C = os.path.join(B, "results"), os.path.join(B, "charts")
os.makedirs(C, exist_ok=True)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # validierte kategoriale Palette (feste Reihenfolge)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False})

ser = pd.read_csv(os.path.join(R, "monatsrenditen_strategien_nach_kosten.csv"), index_col=0)
ser.index = pd.PeriodIndex(ser.index, freq="M")
ETF = ser["World-ETF (100 % Aktien Industrieländer)"]


def roll(r, n=240):
    return np.expm1(np.log1p(r).rolling(n).sum() * 12 / n)


def find(key):
    return [c for c in ser.columns if c.startswith(key)][0]


def panel(ax, keys, labels, title):
    ends = []
    for i, (k, lab) in enumerate(zip(keys, labels)):
        r = ser[find(k)].dropna()
        d = (roll(r) - roll(ETF.reindex(r.index))).dropna() * 100
        x = d.index.to_timestamp()
        ax.plot(x, d.values, color=COL[i], lw=2, label=lab)
        ends.append([d.values[-1], lab, x[-1]])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.055
    ends.sort(key=lambda e: e[0])
    ypos = []
    for e in ends:                       # Direktbeschriftungen entzerren
        y = e[0] if not ypos else max(e[0], ypos[-1] + gap)
        ypos.append(y)
    shift = (sum(e[0] for e in ends) - sum(ypos)) / len(ends)
    for e, y in zip(ends, ypos):
        ax.annotate(e[1], (e[2], e[0]), xytext=(e[2] + pd.Timedelta(days=200), y + shift), textcoords="data", va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))
    ax.axhline(0, color=INK2, lw=1)
    ax.set_title(title, loc="left")
    ax.set_ylabel("Mehrrendite p.a. in %-Punkten")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    ax.margins(x=0.0)


fig, axes = plt.subplots(2, 1, figsize=(11, 9.2), sharex=True)
panel(axes[0], ["70/30 World / Small Cap Value", "Multi-Faktor", "Quality 100", "Value 100"],
      ["70/30 World/Small Value", "Multi-Faktor", "Quality", "Large Value"],
      "Faktor-Tilts: rollierende 20-Jahres-Mehrrendite gegenüber World-ETF (CHF, nach Kosten)")
panel(axes[1], ["Trendfolge World", "Dual Momentum", "80/20 World / CHF-Anleihen", "Permanent Portfolio"],
      ["Trendfolge SMA10", "Dual Momentum", "80/20 Aktien/CHF-Anleihen", "Permanent Portfolio"],
      "Taktische und defensive Modelle: rollierende 20-Jahres-Mehrrendite gegenüber World-ETF")
axes[1].set_xlabel("Ende des 20-Jahres-Fensters (Start 20 Jahre früher; nur ca. 2.6 unabhängige Fenster)")
for ax in axes:
    lim = ax.get_xlim()
    ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.17)
fig.tight_layout()
fig.savefig(os.path.join(C, "01_rollierende_20J_mehrrendite.png"), dpi=200)
plt.close(fig)

# ---- 2) Heatmap Teilperioden (divergierend, neutraler Mittelpunkt)
vs = pd.read_csv(os.path.join(R, "vergleich_vs_world_etf_teilperioden.csv"), index_col=0)
per = ["1975-1989", "1990-1999", "2000-2009", "2010-2019", "2020-2026"]
rows = ["ACWI-ETF", "80/20 World / CHF-Anleihen", "90/10 World / Gold", "Permanent Portfolio", "All Weather", "70/30 World / Small Cap Value",
        "Multi-Faktor", "Quality 100", "Value 100", "Momentum 100", "50/50 USA", "80/20 World / Schweiz", "Trendfolge World", "Dual Momentum", "GTAA 5"]
names = ["ACWI (World + EM)", "80/20 Aktien/CHF-Anleihen", "90/10 Aktien/Gold", "Permanent Portfolio", "All Weather", "70/30 World/Small Value",
         "Multi-Faktor", "Quality", "Large Value", "Momentum", "50/50 USA/ex USA", "80/20 World/Schweiz", "Trendfolge SMA10", "Dual Momentum", "GTAA 5"]
M = np.array([[vs.loc[[i for i in vs.index if i.startswith(r)][0], p] * 100 for p in per] for r in rows])
cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])
fig, ax = plt.subplots(figsize=(8.6, 7.2))
ax.imshow(M, cmap=cmap, vmin=-6, vmax=6, aspect="auto")
ax.set_xticks(range(len(per)), per)
ax.set_yticks(range(len(names)), names)
ax.tick_params(length=0)
ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=9.5, color=INK)
ax.set_xticks(np.arange(-.5, len(per)), minor=True); ax.set_yticks(np.arange(-.5, len(names)), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Mehrrendite p.a. gegenüber World-ETF nach Teilperioden\n(%-Punkte, CHF, nach Kosten; blau = vorn, orange = hinten)", loc="left", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(C, "02_teilperioden_heatmap.png"), dpi=200)
plt.close(fig)

# ---- 3) Drawdowns
cand = pd.read_csv(os.path.join(R, "kandidaten_monatsrenditen.csv"), index_col=0)
cand.index = pd.PeriodIndex(cand.index, freq="M")
dd_src = {"World-ETF (100 % Aktien)": ETF, "V2g: 72 ACWI/18 SCV/10 Gold": cand[[c for c in cand.columns if c.startswith("V2g")][0]],
          "80/20 Aktien/CHF-Anleihen": ser[find("80/20 World / CHF-Anleihen")], "Trendfolge SMA10": ser[find("Trendfolge World")]}
fig, ax = plt.subplots(figsize=(11, 5.2))
for i, (k, r) in enumerate(dd_src.items()):
    r = r.dropna()
    idx = (1 + r).cumprod()
    dd = (idx / idx.cummax() - 1) * 100
    ax.plot(dd.index.to_timestamp(), dd.values, color=COL[i], lw=1.8, label=f"{k} (max. {dd.min():.0f} %)")
ax.axhline(-40, color=INK2, lw=1, ls=(0, (4, 3)))
ax.annotate("genannte Toleranz −40 %", (pd.Timestamp("1976-01-01"), -40), xytext=(0, 4), textcoords="offset points", fontsize=9, color=INK2)
ax.set_title("Drawdowns in CHF (nominal, Monatsende, nach Kosten), 1975–2026", loc="left")
ax.set_ylabel("Rückgang vom Höchststand in %")
ax.legend(loc="lower left", fontsize=9)
ax.margins(x=0)
fig.tight_layout()
fig.savefig(os.path.join(C, "03_drawdowns.png"), dpi=200)
plt.close(fig)

# ---- 4) Sparplan-Endvermögen 20 J. (Spannweiten) und 40-J.-Bootstrap
k = pd.read_csv(os.path.join(R, "kandidaten_kennzahlen_sparplan.csv"), index_col=0)
bs = pd.read_csv(os.path.join(R, "bootstrap_40J_sparplan_real.csv"))
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"wspace": 0.55})
ax = axes[0]
labs = [i.split(":")[0] if i.startswith("V") else i for i in k.index]
y = np.arange(len(k))[::-1]
ax.hlines(y, k["Plan20_P10"] / 1000, k["Plan20_P90"] / 1000, color=COL[0], lw=6, alpha=0.35)
ax.hlines(y, k["Plan20_Min"] / 1000, k["Plan20_Max"] / 1000, color=COL[0], lw=1.5)
ax.plot(k["Plan20_Median"] / 1000, y, "o", color=COL[0], ms=9, mec="white", mew=2)
for yy, v in zip(y, k["Plan20_Median"] / 1000):
    ax.annotate(f"{v:.0f}", (v, yy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.axvline(122, color=INK2, lw=1, ls=(0, (4, 3)))
ax.annotate("eingezahlt 122", (122, y.max() + 0.45), ha="center", fontsize=9, color=INK2)
ax.set_yticks(y, labs)
ax.set_ylim(-0.6, len(k) - 0.3)
ax.set_xlabel("Endvermögen nach 20 Jahren in Tsd. CHF (nominal)")
ax.set_title("Sparplan 2'000 + 500/Monat, 20-J.-Fenster\nPunkt = Median, Balken = P10–P90, Linie = Min–Max", loc="left", fontsize=10.5)
ax.grid(axis="y", visible=False)
ax = axes[1]
b1 = bs[bs.Portfolio.str.startswith("V1")]
y = np.arange(len(b1))[::-1]
ax.hlines(y, b1["2066_P10"] / 1000, b1["2066_P90"] / 1000, color=COL[0], lw=6, alpha=0.35)
ax.plot(b1["2066_Median"] / 1000, y, "o", color=COL[0], ms=9, mec="white", mew=2)
for yy, v in zip(y, b1["2066_Median"] / 1000):
    ax.annotate(f"{v:.0f}", (v, yy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.axvline(242, color=INK2, lw=1, ls=(0, (4, 3)))
ax.annotate("eingezahlt 242", (242, y.max() + 0.45), ha="center", fontsize=9, color=INK2)
ax.set_yticks(y, ["historische Renditen\n(real 6.5 % p.a.)", "Basiserwartung\n(real 4.0 % p.a.)", "schwaches Szenario\n(real 2.5 % p.a.)"])
ax.set_ylim(-0.6, len(b1) - 0.3)
ax.set_xlabel("Depot 2066 in Tsd. CHF von heute (real),\nnach 25 % Entnahme 2046")
ax.set_title("40 Jahre, 100 % globale Aktien (Bootstrap)\nPunkt = Median, Balken = P10–P90", loc="left", fontsize=10.5)
ax.grid(axis="y", visible=False)
fig.subplots_adjust(left=0.17, right=0.98, bottom=0.17, top=0.86)
fig.savefig(os.path.join(C, "04_sparplan_endvermoegen.png"), dpi=200)
plt.close(fig)

# ---- 5) Haushalt: Dotcom-Episode
h = pd.read_csv(os.path.join(R, "haushalt_bausteine_und_episoden.csv"), index_col=0)
sel = ["KI/Halbleiter-Proxy (Elterndepot)", "V1 + 20 % KI/Tech-Satellit", "V1 100 % ACWI", "V2 80 ACWI / 20 SCV", "V2g 72 ACWI / 18 SCV / 10 Gold"]
lab = ["KI-/Halbleiter-Proxy\n(Elterndepot)", "Daria: ACWI +\n20 % Tech-Satellit", "Daria V1:\n100 % ACWI", "Daria V2:\n80 ACWI/20 SCV", "Daria V2g:\n+10 % Gold"]
v = h.loc[sel, "Dotcom 2000-03..2002-09"] * 100
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.set_axisbelow(True)
ax.bar(range(len(v)), v.values, color=COL[0], width=0.55)
for i, x in enumerate(v.values):
    ax.annotate(f"{x:.0f} %", (i, x), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(range(len(v)), lab, fontsize=9)
ax.axhline(0, color=INK2, lw=1)
ax.set_ylabel("Gesamtrendite in CHF, %")
ax.set_title("Stresstest Dotcom-Crash (März 2000 – Sept. 2002), in CHF nach Kosten", loc="left")
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(os.path.join(C, "05_haushalt_dotcom.png"), dpi=200)
plt.close(fig)
print(sorted(os.listdir(C)))
