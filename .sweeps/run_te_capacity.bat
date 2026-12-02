@echo off
rem TE capacity relief, 2026-11-02. Bar: .sweeps\te_capacity_relief_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "te=+v2_te_capacity_relief;te_pfs=+v2_te_capacity_relief,+v2_points_from_stat_line" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\te_capacity_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\te_capacity_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_te_capacity_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\te_capacity_2022-2025_wk3-17.parquet --variant te --out .sweeps\eval_changed_rows_te_capacity.txt >> .sweeps\harness_te_capacity_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_te_capacity.done
