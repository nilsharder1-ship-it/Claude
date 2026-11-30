#!/usr/bin/env bash
# Lädt alle Rohdaten für die Backtests. Quellen: Kenneth French Data Library, SNB-Datenportal, FRED, AQR, GitHub "datasets" (Mirror öffentl. Reihen).
set -u
cd "$(dirname "$0")/data"
mkdir -p french snb fred aqr misc
FF=https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
for f in F-F_Research_Data_Factors_CSV F-F_Research_Data_5_Factors_2x3_CSV F-F_Momentum_Factor_CSV 6_Portfolios_2x3_CSV 6_Portfolios_2x3_Wout_Div_CSV 6_Portfolios_ME_OP_2x3_CSV 6_Portfolios_ME_Prior_12_2_CSV 49_Industry_Portfolios_CSV Portfolios_Formed_on_ME_CSV Portfolios_Formed_on_ME_Wout_Div_CSV Portfolios_Formed_on_VAR_CSV Portfolios_Formed_on_BETA_CSV \
  Developed_3_Factors_CSV Developed_5_Factors_CSV Developed_Mom_Factor_CSV Developed_6_Portfolios_ME_BE-ME_CSV Developed_6_Portfolios_ME_OP_CSV Developed_6_Portfolios_ME_Prior_12_2_CSV Developed_ex_US_3_Factors_CSV Developed_ex_US_6_Portfolios_ME_BE-ME_CSV North_America_3_Factors_CSV Europe_3_Factors_CSV Japan_3_Factors_CSV Asia_Pacific_ex_Japan_3_Factors_CSV Emerging_5_Factors_CSV Emerging_Markets_6_Portfolios_ME_BE-ME_CSV \
  F-F_International_Indices F-F_International_Indices_Wout_Div F-F_International_Countries F-F_International_Countries_Wout_Div; do
  [ -f french/$f.zip ] || curl -s -m 90 -o french/$f.zip "$FF/$f.zip"; unzip -o -q french/$f.zip -d french/$f || echo "FAIL $f"
done
for c in devkum zimoma rendoblim plkopr capchstocki snbgwdzid; do [ -s snb/$c.csv ] || curl -s -m 90 -o snb/$c.csv "https://data.snb.ch/api/cube/$c/data/csv/en"; done
for s in DGS10 GS10 TB3MS DEXSZUS EXSZUS IRLTLT01CHM156N IR3TIB01CHM156N IRSTCI01CHM156N CHECPIALLMINMEI CPIAUCSL DFII10 IRLTLT01DEM156N DGS5 DGS30 GS5 GS20 GS30; do [ -s fred/$s.csv ] || curl -s -m 120 -o fred/$s.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s"; done
GH=https://raw.githubusercontent.com/datasets
[ -s misc/gold_monthly.csv ] || curl -s -m 60 -o misc/gold_monthly.csv $GH/gold-prices/main/data/monthly.csv
[ -s misc/sp500_shiller.csv ] || curl -s -m 60 -o misc/sp500_shiller.csv $GH/s-and-p-500/main/data/data.csv
[ -s misc/gdp.csv ] || curl -s -m 60 -o misc/gdp.csv $GH/gdp/main/data/gdp.csv
