@echo off
rem RB game script by spread (backlog L5), 2026-11-01. Bar: .sweeps\rb_game_script_bar.md (stage 3 gate + addendum: two arms).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "all3=+v2_rb_game_script;rush=+v2_rb_game_script_rush" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\rb_game_script_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\rb_game_script_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_rb_game_script_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\rb_game_script_2022-2025_wk3-17.parquet --variant all3 --out .sweeps\eval_changed_rows_rb_game_script_all3.txt >> .sweeps\harness_rb_game_script_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\rb_game_script_2022-2025_wk3-17.parquet --variant rush --out .sweeps\eval_changed_rows_rb_game_script_rush.txt >> .sweeps\harness_rb_game_script_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_rb_game_script.done
