@echo off
rem Audit lead L3 (2026-10-21): v2_fallback_prior_fast_trust, fast screen (20 weeks) then the full harness. Pre-set bar:
rem methodology 2026-10-21. Waits for the L1 harness so heavy runs never overlap. Snap-guarded.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_qb_implied_td_boost.done goto run
ping -n 61 127.0.0.1 > nul
goto wait
:run
python scripts\run_guarded_harness.py --add v2_fallback_prior_fast_trust --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 4,7,10,13,16 --weekly-csv .sweeps\harness_weekly\l3_fallback_trust_fast_2022-2025_wk4-7-10-13-16.csv > .sweeps\fast_screen_l3_fallback_trust.log 2>&1
python scripts\run_guarded_harness.py --add v2_fallback_prior_fast_trust --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_fallback_prior_fast_trust_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_fallback_prior_fast_trust.done
