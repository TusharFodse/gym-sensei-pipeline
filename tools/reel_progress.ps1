# Live reel progress: one line that redraws in place (no screen clearing), smooth between updates.
#   powershell -ExecutionPolicy Bypass -File tools\reel_progress.ps1 [-Work <reel work folder>] [-Beats 21]
# Reads local files only (progress.txt / beat*.json written by `ats reel`); nothing is sent anywhere.
param(
  [string]$Work = "$PSScriptRoot\..\output\reels\day01\work",
  [int]$Beats = 21
)
$ErrorActionPreference = "SilentlyContinue"
[Console]::CursorVisible = $false
function Fmt([double]$s) { if ($s -lt 0) { $s = 0 }; "{0:00}:{1:00}" -f [math]::Floor($s / 60), [math]::Floor($s % 60) }
function Line([string]$step, [double]$pct, [string]$info, [string]$eta, [ConsoleColor]$c) {
  $w = 30; $fill = [int][math]::Round($w * [math]::Min(1, $pct))
  $bar = ("█" * $fill) + ("░" * ($w - $fill))
  $txt = " {0,-7} {1} {2,5:0.0}%  {3}  ETA {4}" -f $step, $bar, ($pct * 100), $info, $eta
  [Console]::Write("`r" + $txt.PadRight([Console]::WindowWidth - 1))
}
Write-Host "GYM SENSEI REEL  -  live progress   (Ctrl+C stops watching; the render keeps going)" -ForegroundColor Red
Write-Host ("Folder: " + (Resolve-Path $Work -ErrorAction SilentlyContinue)) -ForegroundColor DarkGray
$lastI = -1; $lastSeen = Get-Date; $fps = 0; $gpuShown = $false; $voiceDone = $false
try {
  while ($true) {
    $p = Join-Path $Work "progress.txt"
    if (-not $gpuShown -and (Test-Path (Join-Path $Work "graphics.txt"))) {
      [Console]::Write("`r".PadRight([Console]::WindowWidth - 1) + "`r")
      Write-Host (" GPU    " + (Get-Content (Join-Path $Work "graphics.txt") -Raw).Trim()) -ForegroundColor Cyan
      $gpuShown = $true
    }
    if (Test-Path $p) {
      if (-not $voiceDone) {
        [Console]::Write("`r".PadRight([Console]::WindowWidth - 1) + "`r")
        Write-Host " VOICE  done" -ForegroundColor Green; $voiceDone = $true
      }
      $t = (Get-Content $p -Raw).Trim()
      if ($t -match '(\d+)/(\d+)\s+([\d.]+)s') {
        $i = [int]$matches[1]; $n = [int]$matches[2]; $s = [double]$matches[3]
        if ($t -match 'done') {
          Line "RENDER" 1 "$n/$n frames" "00:00" Green
          Write-Host "`n`n REEL DONE in $(Fmt $s)  ->  output\reels\day01\reel.mp4 (after the final check)" -ForegroundColor Green
          break
        }
        if ($i -ne $lastI) { if ($s -gt 0) { $fps = $i / $s }; $lastI = $i; $lastSeen = Get-Date }
        # estimate between file updates from the measured speed, never past the next checkpoint
        $est = [math]::Min($n - 1, $i + $fps * ((Get-Date) - $lastSeen).TotalSeconds)
        $eta = if ($fps -gt 0) { Fmt (($n - $est) / $fps) } else { "--:--" }
        Line "RENDER" ($est / $n) ("{0}/{1} frames  {2:0.0} fps" -f [int]$est, $n, $fps) $eta White
      }
    } else {
      $done = @(Get-ChildItem $Work -Filter "beat*.json" | Sort-Object CreationTime)
      if ($done.Count -gt 0) {
        $per = ((Get-Date) - $done[0].CreationTime).TotalSeconds / [math]::Max(1, $done.Count)
        Line "VOICE" ($done.Count / $Beats) "$($done.Count)/$Beats beats" (Fmt ($per * ($Beats - $done.Count))) White
      } else { Line "START" 0 "waiting for the reel to start" "--:--" White }
    }
    Start-Sleep -Milliseconds 500
  }
} finally { [Console]::CursorVisible = $true }
