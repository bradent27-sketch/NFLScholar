@echo off
cd /d E:\NFLScholar
python scripts\calibration_lab.py --mode dump --years 2021-2025 --weeks 1-18 --dump-path .sweeps\calibration_lab_v7.csv > .sweeps\calibration_lab_v7_dump.log 2>&1
echo done > .sweeps\calibration_lab_v7_dump.done
