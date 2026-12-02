@echo off
rem Vacancy source order (re-run; run 1 lost the arm to a repeated --variant) + lean points chain, 2026-11-02. Bars: .sweeps\vacancy_source_order_bar.md, .sweeps\points_chain_lean_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "vso=+v2_vacancy_source_order;lean=+v2_points_from_stat_line,-v2_season_anchor,-v2_anchor_s_refit,-v2_expected_points_luck,-v2_luck_te_refit,-v2_luck_qb" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\vso_lean_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\vso_lean_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_vso_lean_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\vso_lean_2022-2025_wk3-17.parquet --variant vso --out .sweeps\eval_changed_rows_vso_rerun.txt >> .sweeps\harness_vso_lean_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\vso_lean_2022-2025_wk3-17.parquet --variant lean --out .sweeps\eval_changed_rows_lean.txt >> .sweeps\harness_vso_lean_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_vso_lean.done
call .sweeps\run_pfs_edges.bat
