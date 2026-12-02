@echo off
rem v2_questionable_rb (A1 follow-up), 2026-11-11. Bar: .sweeps\questionable_rb_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "qrb=+v2_questionable_rb" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\questionable_rb_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\questionable_rb_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_questionable_rb_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\questionable_rb_2022-2025_wk3-17.parquet --variant qrb --out .sweeps\eval_changed_rows_questionable_rb.txt >> .sweeps\harness_questionable_rb_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_questionable_rb.done
