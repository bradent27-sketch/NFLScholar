# Audit fixes 1-2: old-code then new-code week-13 board, back to back, then the comparison. Run detached from E:\NFLScholar.
# cmd /c does the redirection: PowerShell 5.1's *>> wraps python's stderr and mixes encodings in the log.
Set-Location E:\NFLScholar
$out = $args[0]
$log = '.sweeps\audit_2026-12-03\fix12_board_diff.log'
$py = 'python .sweeps\audit_2026-12-03\fix12_board_diff.py'
cmd /c "echo start %DATE% %TIME% > $log"
cmd /c "$py build old `"$out`" >> $log 2>&1"
cmd /c "$py build new `"$out`" >> $log 2>&1"
cmd /c "$py compare `"$out`" >> $log 2>&1"
cmd /c "echo done %DATE% %TIME% >> $log"
