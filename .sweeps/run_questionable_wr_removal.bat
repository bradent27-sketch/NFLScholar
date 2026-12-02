@echo off
rem Remove the Questionable WR cut (v2_questionable_workload), 2026-12-01. Bar: .sweeps\questionable_wr_removal_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "noqwr=-v2_questionable_workload" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\questionable_wr_removal_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\questionable_wr_removal_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_questionable_wr_removal_2022-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "noqwr=-v2_questionable_workload" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\questionable_wr_removal_2026_wk3-10.csv --boards-out .sweeps\harness_boards\questionable_wr_removal_2026_wk3-10.parquet --variant-boards > .sweeps\harness_questionable_wr_removal_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_questionable_wr_removal.done
