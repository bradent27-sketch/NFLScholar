@echo off
rem Mechanism-by-mechanism run (2026-10-24). Bar: methodology 2026-10-24.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --flags v2_channel_matchups,v2_continuous_roles,v2_scheme_matchup,v2_pff_defense_prior_blend,v2_defense_blowout_discount --add v2_no_td_matchup,v2_no_qb_rush_script,v2_no_pace --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\mechanisms_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\mechanisms_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_mechanisms_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_mechanisms.done
