# Sample total host CPU utilization once per second until the stop file exists. Language-independent (CIM class).
# total_pct feeds the host-load rule of the paper (a stage is re-run once if its median exceeds 35 %); wsl_pct
# (vmmemWSL, all WSL2 distributions, as % of the whole host) is diagnostic only.
param([string]$Out = "hostload.csv", [string]$Stop = "hostload.stop")
$ncpu = [Environment]::ProcessorCount
"utc,total_pct,wsl_pct" | Out-File -Encoding utf8 $Out
while (-not (Test-Path $Stop)) {
  $p = Get-CimInstance Win32_PerfFormattedData_PerfProc_Process
  $v = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
  $w = [math]::Round((($p | Where-Object { $_.Name -like 'vmmem*' } | Measure-Object PercentProcessorTime -Sum).Sum) / $ncpu, 1)
  "$([DateTime]::UtcNow.ToString('o')),$v,$w" | Out-File -Encoding utf8 -Append $Out
  Start-Sleep -Seconds 1
}
