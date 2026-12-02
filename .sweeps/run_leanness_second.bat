@echo off
rem Leanness check, second run (2026-10-23): three leaner variants. Bar: methodology 2026-10-23 (second run).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "subtract3=+v2_no_td_matchup,+v2_no_qb_rush_script,+v2_no_pace;lean_alignment=-v2_pff_alignment_matchup,+v2_no_td_matchup,+v2_no_qb_rush_script,+v2_no_pace;lean_defense=-v2_channel_matchups,-v2_continuous_roles,-v2_pff_alignment_matchup,-v2_scheme_matchup,-v2_pff_defense_prior_blend,-v2_defense_blowout_discount,+v2_no_td_matchup,+v2_no_qb_rush_script,+v2_no_pace" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\leanness_second_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\leanness_second_2022-2025_wk3-17.parquet > .sweeps\harness_leanness_second_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_leanness_second.done
