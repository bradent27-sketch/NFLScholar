while (-not (Test-Path 'E:\NFLScholar\.sweeps\harness_alignment_recency.done')) { Start-Sleep 60 }
& powershell -NoProfile -ExecutionPolicy Bypass -File E:\NFLScholar\.sweeps\wait_then_run.ps1 -Bat .sweeps\run_te_route_rise.bat -Name te_route_rise
