@echo off
rem Lone lead back (v2_rb_lone_lead_vacancy) and the revised keep-excluded rule (v2_keep_fully_excluded_no_prior), 2026-10-25.
rem Bars: methodology 2026-10-25 (A lone lead back; Players with every game excluded: result).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "lone_lead=+v2_rb_lone_lead_vacancy;keep_no_prior=+v2_keep_fully_excluded_no_prior" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\lone_lead_keep_no_prior_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\lone_lead_keep_no_prior_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_lone_lead_keep_no_prior_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\lone_lead_keep_no_prior_2022-2025_wk3-17.parquet --variant lone_lead --out .sweeps\eval_changed_rows_lone_lead.txt >> .sweeps\harness_lone_lead_keep_no_prior_2022-2025_wk3-17.log 2>&1
python scripts\eval_restored_players.py --boards .sweeps\harness_boards\lone_lead_keep_no_prior_2022-2025_wk3-17.parquet --variant keep_no_prior --out .sweeps\eval_restored_players_keep_no_prior.txt >> .sweeps\harness_lone_lead_keep_no_prior_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_lone_lead_keep_no_prior.done
