# Starts a heavy run (a .bat) only once no other heavy Python run is going on this machine - this project's harness or capture, or
# CFB Scholar's week_review jobs (ablation_pairs.py, flag_pairs.py) - and commit memory is free. Heavy runs one at a time.
#   powershell -File .sweeps\wait_then_run.ps1 -Bat .sweeps\run_x.bat -Name x
# Create .sweeps\<Name>_waiter.cancel to stop waiting; progress in .sweeps\<Name>_waiter.log.
param([Parameter(Mandatory = $true)][string]$Bat, [Parameter(Mandatory = $true)][string]$Name)
$root = 'E:\NFLScholar'
$log = Join-Path $root ".sweeps\${Name}_waiter.log"
$cancel = Join-Path $root ".sweeps\${Name}_waiter.cancel"
$quietNeeded = 10    # consecutive minutes with no other heavy run
$freeNeededGB = 4    # free commit memory (12, then 6, never came free with only the user app up: the page file shrinks back; a harness needs ~2-3 GB since the 2026-10-24 cache fix)
$heavy = 'week_review[\\/]|ablation_pairs\.py|flag_pairs\.py|backtest_component\.py|run_guarded_harness\.py|capture_stat_blend_traces\.py|deep_audit\.py'
$quiet = 0
while ($true) {
    if (Test-Path $cancel) { "{0}  cancelled" -f (Get-Date -Format 'HH:mm') | Add-Content $log; exit }
    $procs = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -match $heavy })
    $freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 1)
    if ($procs.Count -gt 0) { $quiet = 0 } else { $quiet++ }
    "{0}  heavy={1}  quiet_min={2}  free_commit_GB={3}" -f (Get-Date -Format 'HH:mm'), $procs.Count, $quiet, $freeGB | Add-Content $log
    if ($quiet -ge $quietNeeded -and $freeGB -ge $freeNeededGB) { break }
    Start-Sleep -Seconds 60
}
"{0}  launching {1}" -f (Get-Date -Format 'HH:mm'), $Bat | Add-Content $log
& cmd /c (Join-Path $root $Bat)
"{0}  finished" -f (Get-Date -Format 'HH:mm') | Add-Content $log
