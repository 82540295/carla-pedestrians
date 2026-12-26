# Run a MATLAB script headlessly on this machine.
#
# The MATLAB install at D:\matlab\matlab_2021b cannot shut itself down: both exit and
# quit fail with "function or variable 'Settings' not recognised", which also breaks
# -batch. The workaround is to never ask it to quit - let the script write its results
# to a file, wait for that file, then kill the process.
#
#   pwsh -File tools/run_matlab.ps1 -Script D:\bilm_tip\_port\ml_probe.m -Result D:\bilm_tip\logs\probe.txt
param(
    [Parameter(Mandatory = $true)][string]$Script,
    [Parameter(Mandatory = $true)][string]$Result,
    [string]$Matlab = 'D:\matlab\matlab_2021b\bin\matlab.exe',
    [int]$TimeoutSec = 900
)

if (-not (Test-Path $Script)) { throw "no such script: $Script" }
if (-not (Test-Path $Matlab)) { throw "no matlab at $Matlab" }
Remove-Item $Result -ErrorAction SilentlyContinue

$proc = Start-Process $Matlab -PassThru -ArgumentList @(
    '-nosplash', '-nodesktop', '-r', "run('$Script')"
)

$deadline = (Get-Date).AddSeconds($TimeoutSec)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 5
    if (Test-Path $Result) { break }
    if ($proc.HasExited) { break }
}

if (Test-Path $Result) {
    Get-Content $Result
} else {
    Write-Output "no result file after $TimeoutSec s"
}

if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }