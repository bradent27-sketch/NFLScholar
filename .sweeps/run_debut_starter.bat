@echo off
rem v2_debut_starter_full_role (accuracy idea 6), 2026-11-23. Bar: .sweeps\debut_starter_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "ds=+v2_debut_starter_full_role" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\debut_starter_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\debut_starter_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_debut_starter_2022-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "ds=+v2_debut_starter_full_role" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\debut_starter_2026_wk3-10.csv --boards-out .sweeps\harness_boards\debut_starter_2026_wk3-10.parquet --variant-boards > .sweeps\harness_debut_starter_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_debut_starter.done
