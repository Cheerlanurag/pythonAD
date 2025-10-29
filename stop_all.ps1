<#!
Stop all portfolio apps by killing processes bound to their ports.

Usage:
  powershell -ExecutionPolicy Bypass -File .\stop_all.ps1
#>

param(
  [int[]]$Ports = @(8501,8502,8504,8505,8506)
)

foreach ($p in $Ports) {
  Write-Host "Stopping port $p..." -ForegroundColor Yellow
  $conns = netstat -ano | Select-String -Pattern ":$p" | ForEach-Object { $_.ToString() }
  $pids = @()
  foreach ($line in $conns) {
    $parts = $line -split "\s+"
    if ($parts.Length -ge 5) { $pids += $parts[-1] }
  }
  $pids = $pids | Sort-Object -Unique | Where-Object { $_ -match '^[0-9]+$' }
  foreach ($procId in $pids) {
    try { Stop-Process -Id $procId -Force -ErrorAction Stop; Write-Host "  Killed PID $procId" -ForegroundColor Green }
    catch { Write-Host ("  Could not kill PID {0}: {1}" -f $procId, $_.Exception.Message) -ForegroundColor Red }
  }
}

Write-Host "Done." -ForegroundColor Green
