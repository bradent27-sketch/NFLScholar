@echo off
rem Relaunch 2026-10-26: the first run of this harness ran out of memory at 20:3x when CFB week_review jobs (4 x ~5.7 GB) started right after it.
rem Three audit candidates (v2_share_prior_shrink, v2_partial_game_role_carry, v2_share_recency). Bar: methodology 2026-10-26 (sense-check audit).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "shrink=+v2_share_prior_shrink;partial=+v2_partial_game_role_carry;recency=+v2_share_recency" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\audit_share_partial_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\audit_share_partial_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_audit_share_partial_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\audit_share_partial_2022-2025_wk3-17.parquet --variant shrink --out .sweeps\eval_changed_rows_share_shrink.txt >> .sweeps\harness_audit_share_partial_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\audit_share_partial_2022-2025_wk3-17.parquet --variant partial --out .sweeps\eval_changed_rows_partial_role.txt >> .sweeps\harness_audit_share_partial_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\audit_share_partial_2022-2025_wk3-17.parquet --variant recency --out .sweeps\eval_changed_rows_share_recency.txt >> .sweeps\harness_audit_share_partial_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_audit_share_partial.done
