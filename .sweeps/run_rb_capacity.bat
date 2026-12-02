@echo off
rem RB capacity relief (+ TE relief arm), 2026-11-02. Bar: .sweeps\rb_capacity_relief_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "rb6=+v2_rb_capacity_relief;rb6_te=+v2_rb_capacity_relief,+v2_te_capacity_relief" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\rb_capacity_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\rb_capacity_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_rb_capacity_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\rb_capacity_2022-2025_wk3-17.parquet --variant rb6 --out .sweeps\eval_changed_rows_rb_capacity.txt >> .sweeps\harness_rb_capacity_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_rb_capacity.done
