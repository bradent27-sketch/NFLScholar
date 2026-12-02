@echo off
rem Points from the stat line in weeks 1-2 (RB/WR/TE), 2026-11-02. Bar: .sweeps\points_from_stat_line_edges_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "e12=+v2_points_from_stat_line,+v2_points_from_stat_line_edges" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 1-2 --weekly-csv .sweeps\harness_weekly\pfs_edges_2022-2025_wk1-2.csv --boards-out .sweeps\harness_boards\pfs_edges_2022-2025_wk1-2.parquet --variant-boards > .sweeps\harness_pfs_edges_2022-2025_wk1-2.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\pfs_edges_2022-2025_wk1-2.parquet --variant e12 --out .sweeps\eval_changed_rows_pfs_edges.txt >> .sweeps\harness_pfs_edges_2022-2025_wk1-2.log 2>&1
echo done > .sweeps\harness_pfs_edges.done
call .sweeps\run_te_capacity.bat
