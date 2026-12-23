# Push the CARLA/KITTI frame dataset to tipshuju/shujuji in per-sequence commits.
# Large single pushes get dropped by the server ("unexpected disconnect"), so each
# sequence directory is committed and pushed on its own.
$ErrorActionPreference = 'Continue'
$env:GIT_TERMINAL_PROMPT = '0'
$wt = 'D:\NLM_2026\data_1128'
$gd = 'D:\bilm_tip\mirror\frames.git'
$url = 'https://82540295:WW9gqwVGCMqpNEeOyke1@git.code.tencent.com/tipshuju/shujuji.git'

if (Test-Path $gd) { Remove-Item $gd -Recurse -Force }
if (Test-Path "$wt\.git") { Remove-Item "$wt\.git" -Force }
git init -q --separate-git-dir=$gd $wt
git -C $wt config core.autocrlf false
git -C $wt config user.name '825404295'
git -C $wt config user.email '852404295@qq.com'
git -C $wt config pack.window 0
git -C $wt config pack.compression 1
git -C $wt config http.version HTTP/1.1
git -C $wt config http.postBuffer 524288000
git -C $wt remote add origin $url

function Push-WithRetry {
    param([string]$label)
    for ($i = 1; $i -le 3; $i++) {
        git -C $wt push -q origin master 2>&1 | Out-String | Write-Output
        if ($LASTEXITCODE -eq 0) { Write-Output "PUSH OK  $label (attempt $i)"; return $true }
        Write-Output "PUSH RETRY $label (attempt $i)"
        Start-Sleep -Seconds 10
    }
    Write-Output "PUSH FAILED $label"
    return $false
}

git -C $wt add README-MIRROR.md
git -C $wt commit -q -m 'Frame dataset: README and manifest'
Push-WithRetry 'readme' | Out-Null

$seqs = Get-ChildItem "$wt\NLM_Repro_Assets_20261128\datasets" -Directory | Sort-Object Name
foreach ($s in $seqs) {
    $rel = "NLM_Repro_Assets_20261128/datasets/$($s.Name)"
    git -C $wt add -- $rel
    git -C $wt commit -q -m "frames: $($s.Name) ($((Get-ChildItem $s.FullName -File | Measure-Object).Count) files)"
    Push-WithRetry $s.Name | Out-Null
}
git -C $wt log --oneline | Select-Object -First 3
Write-Output 'DONE'