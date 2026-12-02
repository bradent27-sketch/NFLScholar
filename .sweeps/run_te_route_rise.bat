@echo off
rem v2_te_route_rise (trr) and v2_wr_route_rise (wrr), 2026-11-16. Bar: .sweeps\te_route_rise_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "trr=+v2_te_route_rise;wrr=+v2_wr_route_rise" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\te_route_rise_2024-2025_wk3-17.csv --boards-out .sweeps\harness_boards\te_route_rise_2024-2025_wk3-17.parquet --variant-boards > .sweeps\harness_te_route_rise_2024-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "trr=+v2_te_route_rise;wrr=+v2_wr_route_rise" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\te_route_rise_2026_wk3-10.csv --boards-out .sweeps\harness_boards\te_route_rise_2026_wk3-10.parquet --variant-boards > .sweeps\harness_te_route_rise_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_te_route_rise.done
