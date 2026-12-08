# prepare_samples.ps1
# Turns a phone/webcam recording into the three files TASKS.md expects:
#   samples/host_10min.mp4      (720x1280 portrait by default, or 1280x720 landscape; 25 fps, H.264 + AAC, max 10 min)
#   samples/script_en.txt       (copied from the script you read)
#   samples/voice_ref_30s.wav   (30 s, 24 kHz mono, cut from a clean part of the recording)
#
# Usage (from the repo root):
#   .\prepare_samples.ps1 -Recording "D:\phone\VID_20261208.mp4" -Script ".\script_en.txt" -VoiceStart 45
#
# -VoiceStart  = second in the recording where 30 s of clean, continuous speech begins
#                (no grinder noise, no long pauses). Default 30.
# -Orientation = portrait (720x1280, default: phone/live-commerce framing, face stays large)
#                or landscape (1280x720). The source is scaled to fit and padded only if its aspect differs.

param(
    [Parameter(Mandatory = $true)] [string] $Recording,
    [Parameter(Mandatory = $true)] [string] $Script,
    [int] $VoiceStart = 30,
    [ValidateSet("portrait", "landscape")] [string] $Orientation = "portrait"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw "ffmpeg not found on PATH. Install it (e.g. 'winget install Gyan.FFmpeg') and reopen the terminal."
}
if (-not (Test-Path $Recording)) { throw "Recording not found: $Recording" }
if (-not (Test-Path $Script))    { throw "Script not found: $Script" }

New-Item -ItemType Directory -Force -Path "samples" | Out-Null

# 1) Video: up to 10 minutes, scaled to 720p (keeps aspect, pads if needed), 25 fps, phone rotation applied
if ($Orientation -eq "portrait") { $W = 720; $H = 1280 } else { $W = 1280; $H = 720 }
Write-Host "Converting video to ${W}x${H} @ 25 fps..."
ffmpeg -y -hide_banner -loglevel error -i $Recording -t 600 `
    -vf "scale=${W}:${H}:force_original_aspect_ratio=decrease,pad=${W}:${H}:(ow-iw)/2:(oh-ih)/2,fps=25,format=yuv420p" `
    -c:v libx264 -preset veryfast -crf 18 `
    -c:a aac -b:a 160k -ar 48000 -ac 1 `
    "samples\host_10min.mp4"

# 2) Script
Copy-Item -Force $Script "samples\script_en.txt"

# 3) Voice reference: 30 s, 24 kHz mono, light high-pass to remove rumble, loudness normalised
Write-Host "Cutting voice reference from ${VoiceStart}s..."
ffmpeg -y -hide_banner -loglevel error -ss $VoiceStart -t 30 -i $Recording -vn `
    -af "highpass=f=80,loudnorm=I=-20:TP=-2:LRA=11" `
    -ar 24000 -ac 1 -c:a pcm_s16le `
    "samples\voice_ref_30s.wav"

# Report
$dur = ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "samples\host_10min.mp4"
$res = ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "samples\host_10min.mp4"
$ref = ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "samples\voice_ref_30s.wav"
Write-Host ""
Write-Host ("host_10min.mp4     : {0:N1} s, {1}" -f [double]$dur, $res)
Write-Host ("voice_ref_30s.wav  : {0:N1} s" -f [double]$ref)
Write-Host ("script_en.txt      : {0} lines" -f (Get-Content "samples\script_en.txt" | Where-Object { $_.Trim() -ne "" }).Count)
if ([double]$dur -lt 480) { Write-Warning "Video is shorter than 8 minutes. T3 (VAD) expects a long clip; consider recording more." }
Write-Host "Done. Listen to samples\voice_ref_30s.wav once: if it has noise or long silences, rerun with a different -VoiceStart."
