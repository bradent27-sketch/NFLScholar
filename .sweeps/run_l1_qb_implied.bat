@echo off
rem Audit lead L1 (2026-10-21): v2_qb_implied_td_boost, fast screen (20 weeks) then the full harness. Pre-set bar: methodology
rem 2026-10-21. Waits for the fast-screen validation run so heavy runs never overlap. Snap-guarded.
cd /d E:\NFLScholar
:wait
if exist .sweeps\fast_screen_validation.done goto run
ping -n 61 127.0.0.1 > nul
goto wait
:run
python scripts\run_guarded_harness.py --add v2_qb_implied_td_boost --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 4,7,10,13,16 --weekly-csv .sweeps\harness_weekly\l1_qb_implied_fast_2022-2025_wk4-7-10-13-16.csv > .sweeps\fast_screen_l1_qb_implied.log 2>&1
python scripts\run_guarded_harness.py --add v2_qb_implied_td_boost --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_qb_implied_td_boost_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_qb_implied_td_boost.done
