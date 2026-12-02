@echo off
rem Calibration audit (2026-10-28): today's model on 2026 weeks 3-7 (the true out-of-sample season for lines fit on 2021-2025).
cd /d E:\NFLScholar
python -c "from scripts.capture_stat_blend_traces import install_snap_guard; install_snap_guard(); import runpy, sys; sys.argv=['scripts/calibration_lab.py','--mode','dump','--years','2026-2026','--weeks','3-7','--dump-path','.sweeps/calibration_lab_v8_2026.csv']; runpy.run_path('scripts/calibration_lab.py', run_name='__main__')" > .sweeps\calibration_lab_v8_2026.log 2>&1
echo done > .sweeps\calibration_lab_v8_2026.done
