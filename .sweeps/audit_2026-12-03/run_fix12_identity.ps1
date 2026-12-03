# Audit fixes 1-2: historical boards (2022 wk5, 2023 wk9, 2024 wk12, 2025 wk15) old code then new code, then board_identity's
# exact compare. Run detached from E:\NFLScholar.
Set-Location E:\NFLScholar
$log = '.sweeps\audit_2026-12-03\fix12_identity.log'
$py = 'python .sweeps\audit_2026-12-03\fix12_identity.py'
cmd /c "echo start %DATE% %TIME% > $log"
cmd /c "$py old 2 4 6 9 >> $log 2>&1"
cmd /c "$py new 2 4 6 9 >> $log 2>&1"
cmd /c "python .sweeps\board_identity.py compare fix12_old fix12_new >> $log 2>&1"
cmd /c "echo done %DATE% %TIME% >> $log"
