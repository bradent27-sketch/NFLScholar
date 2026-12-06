@echo off
rem v2_rain_adjustment regression check after the 2026-12-06 ship (ablation: DEFAULT vs DEFAULT minus the flag).
rem Bar 2 in docs\rain_adjustment_2026-12-05.md: no START scope a significant regression from the flag.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "norain=-v2_rain_adjustment" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\rain_adjustment_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\rain_adjustment_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_rain_adjustment_2022-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "norain=-v2_rain_adjustment" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\rain_adjustment_2026_wk3-10.csv --boards-out .sweeps\harness_boards\rain_adjustment_2026_wk3-10.parquet --variant-boards > .sweeps\harness_rain_adjustment_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_rain_adjustment.done
