@echo off
rem Players with every game excluded stay on the board (2026-10-25). Bar: methodology 2026-10-25 (Players with every game excluded).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "keep_excluded=+v2_keep_fully_excluded_history" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\keep_excluded_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\keep_excluded_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_keep_excluded_2022-2025_wk3-17.log 2>&1
python scripts\eval_restored_players.py --boards .sweeps\harness_boards\keep_excluded_2022-2025_wk3-17.parquet --variant keep_excluded --out .sweeps\eval_restored_players.txt >> .sweeps\harness_keep_excluded_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_keep_excluded.done
