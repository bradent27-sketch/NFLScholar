@echo off
rem Points-scale re-fit dump (2026-10-25): the silent-games model (silent_snapcurve_lite, the silent-games run's winner by its
rem pre-set rule) as the harness base arm, every pipeline stage, 2021-2025 weeks 1-18. Bar: methodology 2026-10-25 (points-scale re-fit).
cd /d E:\NFLScholar
python -c "from scripts.capture_stat_blend_traces import install_snap_guard; install_snap_guard(); import runpy, sys; sys.argv=['scripts/calibration_lab.py','--mode','dump','--years','2021-2025','--weeks','1-18','--dump-path','.sweeps/calibration_lab_silent.csv','--extra-features','v2_silent_games,v2_silent_participation,v2_historical_ourlads','--remove-features','v2_rb_participation,v2_backup_te_discount']; runpy.run_path('scripts/calibration_lab.py', run_name='__main__')" > .sweeps\calibration_lab_silent.log 2>&1
echo done > .sweeps\calibration_lab_silent.done
