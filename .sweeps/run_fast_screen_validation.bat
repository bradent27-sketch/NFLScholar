@echo off
rem Fast-screen validation (model audit step 5, 2026-10-21): 20 fixed weeks (4,7,10,13,16 of 2022-2025), both arms built,
rem eight flags whose full-harness results are known. One base build per week shared by every variant. Snap-guarded.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --flags v2_qb1_latest_game_starter,v2_qb1_probable_starter_fallback,v2_role_confidence_reversed_wrte,v2_expected_points_luck,v2_top_end_yardage --add v2_venue_mult,v2_qb_style_blend_k80,v2_no_history_exclusions --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 4,7,10,13,16 --weekly-csv .sweeps\harness_weekly\fast_screen_validation_2022-2025_wk4-7-10-13-16.csv > .sweeps\fast_screen_validation.log 2>&1
echo done > .sweeps\fast_screen_validation.done
