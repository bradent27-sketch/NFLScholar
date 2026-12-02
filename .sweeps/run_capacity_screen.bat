@echo off
rem Pass-capacity relief screen (backs 0.4-0.8, TE 0.6-0.9), 2026-11-02. Bar: .sweeps\capacity_relief_screen_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "rb40=+v2_rb_capacity_relief_e40;rb50=+v2_rb_capacity_relief_e50;rb70=+v2_rb_capacity_relief_e70;rb80=+v2_rb_capacity_relief_e80;te60=+v2_te_capacity_relief_e60;te75=+v2_te_capacity_relief_e75;te90=+v2_te_capacity_relief_e90" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\capacity_screen_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\capacity_screen_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_capacity_screen_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_capacity_screen.done
