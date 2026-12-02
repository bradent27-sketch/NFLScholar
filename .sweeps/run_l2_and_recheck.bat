@echo off
rem Audit lead L2 WR part (v2_vacancy_lead_share_050, add) plus the step-6 re-check of v2_top_end_yardage and
rem v2_expected_points_luck (ablate), one full harness run with a shared base. Pre-set bars: methodology 2026-10-21.
rem Waits for the L3 harness so heavy runs never overlap. Snap-guarded.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_fallback_prior_fast_trust.done goto run
ping -n 61 127.0.0.1 > nul
goto wait
:run
python scripts\run_guarded_harness.py --add v2_vacancy_lead_share_050 --flags v2_top_end_yardage,v2_expected_points_luck --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_l2_lead_share_and_recheck_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_l2_lead_share_and_recheck.done
