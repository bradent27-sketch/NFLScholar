@echo off
rem Backtest leaks D6 / N4: the roster as of the target week, run 2 (QB room fix), 2026-11-01. Bar: .sweeps\point_in_time_roster_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "pit=+v2_point_in_time_roster" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\point_in_time_roster_v2_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\point_in_time_roster_v2_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_point_in_time_roster_v2_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\point_in_time_roster_v2_2022-2025_wk3-17.parquet --variant pit --out .sweeps\eval_changed_rows_point_in_time_roster_v2.txt >> .sweeps\harness_point_in_time_roster_v2_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_point_in_time_roster_v2.done
