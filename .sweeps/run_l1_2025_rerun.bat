@echo off
rem Re-run of v2_qb_implied_td_boost on 2025 only (the L1 full run's 2025 inputs differed from every other run). Waits for
rem the shared L2/recheck run so heavy runs never overlap. Snap-guarded.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_l2_lead_share_and_recheck.done goto run
ping -n 61 127.0.0.1 > nul
goto wait
:run
python scripts\run_guarded_harness.py --add v2_qb_implied_td_boost --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\l1_qb_implied_rerun_2025_wk3-17.csv > .sweeps\harness_qb_implied_td_boost_rerun_2025_wk3-17.log 2>&1
echo done > .sweeps\harness_qb_implied_td_boost_rerun_2025.done
