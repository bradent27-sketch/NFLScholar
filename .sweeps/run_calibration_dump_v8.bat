@echo off
rem Calibration audit dump (2026-10-28, user: "check and make sure we are calibrating to the best of our ability"): today's shipped
rem 72-flag model as the harness base arm (+ v2_historical_ourlads for week 1), every pipeline stage, 2021-2025 weeks 1-18. The
rem 2026-10-25 dump (calibration_lab_silent) was of silent_snapcurve_lite (RB participation and backup-TE discount off), not what shipped.
cd /d E:\NFLScholar
python -c "from scripts.capture_stat_blend_traces import install_snap_guard; install_snap_guard(); import runpy, sys; sys.argv=['scripts/calibration_lab.py','--mode','dump','--years','2021-2025','--weeks','1-18','--dump-path','.sweeps/calibration_lab_v8.csv','--extra-features','v2_historical_ourlads']; runpy.run_path('scripts/calibration_lab.py', run_name='__main__')" > .sweeps\calibration_lab_v8.log 2>&1
echo done > .sweeps\calibration_lab_v8.done
