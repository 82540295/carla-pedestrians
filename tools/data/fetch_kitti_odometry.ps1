#requires -Version 7.0
<#
.SYNOPSIS
    Fetch the KITTI odometry grayscale frames used by the TIP experiments.

.DESCRIPTION
    KITTI ships all 22 odometry sequences in one ~22 GB archive. This script
    downloads it to a scratch directory, extracts only the requested sequences
    (plus poses and calibration, which come as separate small archives), and
    then deletes the big archive unless -KeepArchive is given.

    The frames are not kept in the repository. tools/mirror/README.md explains
    where the derived products live.

.PARAMETER Dest
    Where the KITTI tree is laid out, in the usual dataset/sequences/<seq> shape.

.PARAMETER Sequences
    Odometry sequences to extract, e.g. 00 05 06.

.PARAMETER Work
    Scratch directory for the archives.

.PARAMETER KeepArchive
    Keep data_odometry_gray.zip after extraction.

.EXAMPLE
    pwsh -File tools/data/fetch_kitti_odometry.ps1 -Dest D:\bilm_tip\data\kitti_odom
#>
param(
    [string]$Dest,
    [string[]]$Sequences = @('00', '05', '06'),
    [string]$Work = 'D:\bilm_tip\_dl',
    [switch]$KeepArchive
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Dest) { $Dest = Join-Path $repoRoot 'data\kitti_odom' }

$baseUrl = 'https://s3.eu-central-1.amazonaws.com/avg-kitti'
$grayZip = Join-Path $Work 'data_odometry_gray.zip'
$posesZip = Join-Path $Work 'data_odometry_poses.zip'
$calibZip = Join-Path $Work 'data_odometry_calib.zip'

New-Item -ItemType Directory -Force -Path $Work, $Dest | Out-Null
$python = 'C:\Users\82540\AppData\Local\Programs\Python\Python312\python.exe'

function Get-Archive {
    param([string]$Url, [string]$Target)
    # -C - resumes a partial file; the certificate revocation check on this
    # machine breaks HTTPS for curl, hence --ssl-no-revoke.
    & curl.exe -L --ssl-no-revoke -C - --retry 8 --retry-delay 5 --retry-all-errors `
        --connect-timeout 30 -o $Target $Url
    if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) for $Url" }
}

Write-Host "== grayscale archive =="
Get-Archive "$baseUrl/data_odometry_gray.zip" $grayZip
$sizeGb = [math]::Round((Get-Item $grayZip).Length / 1GB, 2)
Write-Host "   $grayZip  $sizeGb GB"
if ($sizeGb -lt 20) { throw "archive looks truncated ($sizeGb GB); expected about 22 GB" }

Write-Host "== poses and calibration =="
Get-Archive "$baseUrl/data_odometry_poses.zip" $posesZip
Get-Archive "$baseUrl/data_odometry_calib.zip" $calibZip

Write-Host "== extracting sequences $($Sequences -join ' ') =="
$seqList = ($Sequences | ForEach-Object { "'$_'" }) -join ','
$extract = @"
import sys, zipfile
zip_path, dest, seqs = sys.argv[1], sys.argv[2], set(sys.argv[3].split(','))
prefixes = tuple('dataset/sequences/%s/' % s for s in seqs)
kept = 0
with zipfile.ZipFile(zip_path) as zf:
    names = [n for n in zf.namelist() if n.startswith(prefixes) and not n.endswith('/')]
    for i, n in enumerate(names, 1):
        zf.extract(n, dest)
        kept += 1
        if i % 2000 == 0:
            print('  %d/%d' % (i, len(names)), flush=True)
print('extracted %d files' % kept)
"@
& $python -c $extract $grayZip $Dest ($Sequences -join ',')

foreach ($z in @($posesZip, $calibZip)) {
    Write-Host "== extracting $(Split-Path -Leaf $z) =="
    & $python -c @"
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    zf.extractall(sys.argv[2])
print('ok')
"@ $z $Dest
}

if (-not $KeepArchive) {
    Write-Host "== dropping the archive =="
    Remove-Item -LiteralPath $grayZip -Force
}

$seqRoot = Join-Path $Dest 'dataset\sequences'
foreach ($s in $Sequences) {
    $d = Join-Path $seqRoot $s
    $n = (Get-ChildItem (Join-Path $d 'image_0') -File -ErrorAction SilentlyContinue | Measure-Object).Count
    Write-Host "   seq $s : $n left images"
}
Write-Host "done"