@echo off
rem Backup-TE candidates (2026-10-22), one shared full harness run: v2_backup_te_activity, v2_te_fill_in_role, and both.
rem Pre-set bars: methodology 2026-10-22. Waits for the confirming run so heavy runs never overlap. Snap-guarded.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_confirm_l1_l2_l3.done goto run
ping -n 61 127.0.0.1 > nul
goto wait
:run
python scripts\run_guarded_harness.py --add v2_backup_te_activity,v2_te_fill_in_role --add-group v2_backup_te_activity,v2_te_fill_in_role --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_te_room_shared_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_te_room_shared.done
