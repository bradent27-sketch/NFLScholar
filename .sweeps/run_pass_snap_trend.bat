@echo off
rem v2_recal_pass_snap_trend replacing the route rise (accuracy ideas 1-2), 2026-11-23. Bar: .sweeps\pass_snap_trend_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "pst=-v2_wr_route_rise,-v2_te_route_rise,+v2_recal_pass_snap_trend" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\pass_snap_trend_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\pass_snap_trend_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_pass_snap_trend_2022-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "pst=-v2_wr_route_rise,-v2_te_route_rise,+v2_recal_pass_snap_trend" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\pass_snap_trend_2026_wk3-10.csv --boards-out .sweeps\harness_boards\pass_snap_trend_2026_wk3-10.parquet --variant-boards > .sweeps\harness_pass_snap_trend_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_pass_snap_trend.done
