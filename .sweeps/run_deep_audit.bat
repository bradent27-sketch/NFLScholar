@echo off
rem Deep audit (2026-10-28): today's 76-flag board, 2021-2026 weeks 1-18, captured once; baselines, segments, boosted residual
rem search, prop distributions and the 2026 posted-line record. Results in .sweeps\deep_audit\REPORT.md.
cd /d E:\NFLScholar
python scripts\deep_audit.py --stage all > .sweeps\deep_audit.log 2>&1
echo done > .sweeps\deep_audit.done
