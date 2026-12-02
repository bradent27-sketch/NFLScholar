# Starts the family-ablation harness (.sweeps\run_leanness_families.bat) only once no other heavy Python run is going on this
# machine and memory is free. 2026-10-23: the first launch died out of memory at 13:47, alongside CFB Scholar's ablation_pairs.py
# runs and two preview servers. Heavy runs one at a time. Create .sweeps\leanness_waiter.cancel to stop waiting.
$root = 'E:\NFLScholar'
$log = Join-Path $root '.sweeps\leanness_waiter.log'
$cancel = Join-Path $root '.sweeps\leanness_waiter.cancel'
$quietNeeded = 10    # consecutive minutes with no other heavy run
$freeNeededGB = 6    # free commit memory (12 never came free on 2026-10-23: the page file shrinks back)
$heavy = 'ablation_pairs\.py|backtest_component\.py|run_guarded_harness\.py|capture_stat_blend_traces\.py'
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
"{0}  launching run_leanness_families.bat" -f (Get-Date -Format 'HH:mm') | Add-Content $log
& cmd /c (Join-Path $root '.sweeps\run_leanness_families.bat')
"{0}  harness finished" -f (Get-Date -Format 'HH:mm') | Add-Content $log
