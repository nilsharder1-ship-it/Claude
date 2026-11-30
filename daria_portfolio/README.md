# Portfolio-Plan Daria – Backtests

Code, aufbereitete Daten, Ergebnistabellen und Grafiken zum Bericht `reports/Portfolioplan Daria.md`.

## Ablauf

```bash
bash download_data.sh      # Rohdaten laden (French Data Library, SNB, FRED, AQR, GitHub-Mirrors)
python3 build_data.py      # Monatsrenditen in CHF bauen -> data/processed/
python3 backtest.py        # 31 Allokationsmodelle 1975-2026 -> results/
python3 robustness.py      # Teilperioden, Parameter, Faktoren 1990+, USA 1927+, Sparplan, Glidepath, Bootstrap
python3 household.py       # Haushaltssicht (KI-/Halbleiter-Proxy + Darias Varianten)
python3 charts.py          # Grafiken -> charts/
```

Benötigt: Python 3 mit pandas, numpy, openpyxl, matplotlib. Die Rohdaten liegen nicht im Repository
(`data/french`, `data/snb`, `data/fred`, `data/aqr`, `data/misc` werden vom Download-Skript neu angelegt).

Umgebungsvariablen: `W75` (US-Gewicht im Welt-Proxy Anfang 1975, Standard 0.57) für `build_data.py`,
`TAU` (Grenzsteuersatz auf Erträge, Standard 0.30) für `backtest.py`.

## Wichtige Einschränkungen

- Der Benchmark ist ein **Proxy** für den MSCI World Net Return (aus French-Daten gebaut), keine MSCI-Originalreihe.
- Start 1975 (für Aktien ex USA gibt es davor keine frei verfügbaren Monatsdaten).
- Gold beruht auf Monatsmittelkursen (Volatilität unterschätzt); Rohstoffe ab 06/2025 ohne Daten.
- Faktorportfolios sind Papierportfolios mit geschätzten Kostenabschlägen.
- Nur rund 2.6 unabhängige 20-Jahres-Fenster im Zeitraum 1975–2026.

Details zu Methodik und Annahmen: `research_notes/Portfolioplan Daria/09_backtest_ergebnisse_und_planvorgaben.md`.
