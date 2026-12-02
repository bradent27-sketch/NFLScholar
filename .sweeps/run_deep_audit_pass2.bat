@echo off
rem Deep audit pass 2 (2026-10-28): on pass 1's panel - week windows 1/2/18, the overshoot follow-through, prop engines on
rem recalibrated means and full-feature quantile boosting. Results in .sweeps\deep_audit\REPORT_PASS2.md.
cd /d E:\NFLScholar
python scripts\deep_audit.py --stage pass2 > .sweeps\deep_audit_pass2.log 2>&1
echo done > .sweeps\deep_audit_pass2.done
