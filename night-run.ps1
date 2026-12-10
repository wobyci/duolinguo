# night-run.ps1
# Runs Claude Code headless overnight, one TASKS.md task per run, and survives the 5-hour usage limit.
#
# What it handles:
#   - Usage limit hit  -> reads the reset time from Claude's message, sleeps until then (+2 min), continues
#                         (falls back to 30 -> 60 min back-off if the reset time can't be read)
#   - Reset time after the stop time -> exits cleanly instead of waiting
#   - Same task stuck across 4 runs (crash, timeout) -> runner marks it [!] and moves on
#   - Keeps Windows awake only while this script runs (no power settings changed)
#
#   - Before the first task, checks that .venv has the right PyTorch build for this machine's GPU
#     (tools/setup_env.py --check, machines listed in platforms/machines.json); stops if not
#
# Usage (repo root, on branch night/lipsync):
#   .\night-run.ps1                      # stops at 07:00 tomorrow
#   .\night-run.ps1 -StopAt "06:30" -Model sonnet
#   .\night-run.ps1 -Model opus -Effort max   # best model, deepest thinking (uses the usage limit fastest)
#
# Per task: a tag on the task's line in TASKS.md overrides -Model / -Effort for that task only, e.g.
#   - [ ] **T27 Mandarin dub and lip-sync previews** `model=sonnet effort=high`

param(
    [string] $Repo   = (Get-Location).Path,
    [string] $StopAt = "07:00",          # local time, next occurrence
    [string] $Model  = "",               # e.g. "sonnet" to stretch the usage limit further; empty = your default
    [ValidateSet("", "low", "medium", "high", "xhigh", "max")]
    [string] $Effort = "",               # thinking effort per run; empty = your default
    [int]    $MaxStuckRuns = 4
)

$ErrorActionPreference = "Stop"
Set-Location $Repo
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$runnerLog = "logs\runner-$(Get-Date -Format yyyyMMdd).log"

function Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $runnerLog -Value $line
}

# ---- Keep the PC awake while this script runs ----
Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
"@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null

# ---- Use the repo's Python 3.11 venv (CUDA PyTorch) for every python/pip/pytest call ----
$venv = Join-Path $Repo ".venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) { throw "Missing $venv. Create it with: py -3.11 tools\setup_env.py" }
$env:VIRTUAL_ENV = $venv
$env:PATH = "$venv\Scripts;$env:PATH"

# ---- Stop time ----
$stopTime = [datetime]::Today.Add([timespan]::Parse($StopAt))
if ($stopTime -le (Get-Date)) { $stopTime = $stopTime.AddDays(1) }
Log "Night run started. Stop at $stopTime. Repo: $Repo. Model: $(if ($Model) { $Model } else { 'default' }). Effort: $(if ($Effort) { $Effort } else { 'default' })"

# ---- Which machine is this, and is .venv right for its GPU? (platforms/machines.json) ----
# A wrong PyTorch build (e.g. cu124 on an RTX 50 GPU) would make every GPU task fail all night.
$envCheck = & python tools\setup_env.py --check 2>&1 | Out-String
$envCheckExit = $LASTEXITCODE
$machineLine = ($envCheck.Trim() -split "`r?`n")[-1]
Log "Environment: $machineLine"
if ($envCheckExit -ne 0) {
    Log "Environment check failed. Fix it with: py -3.11 tools\setup_env.py   Output:`n$envCheck"
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
    exit 1
}

# ---- Helpers ----
function Get-FirstOpenTask {
    $m = Select-String -Path "TASKS.md" -Pattern '^\s*- \[ \]\s*(.+)$' | Select-Object -First 1
    if ($m) { return $m.Matches[0].Groups[1].Value.Trim() } else { return $null }
}

# Model and effort for one task: its `model=... effort=...` tag, falling back to -Model / -Effort
function Get-TaskModel([string]$taskText) {
    $m = $Model; $e = $Effort
    foreach ($tag in [regex]::Matches($taskText, '`([^`]*)`')) {
        $body = $tag.Groups[1].Value
        if ($body -match '(?:^|\s)model=([\w.\-]+)') { $m = $Matches[1] }
        if ($body -match '(?:^|\s)effort=(low|medium|high|xhigh|max)(?:\s|$)') { $e = $Matches[1] }
    }
    return @($m, $e)
}

# State of every task in TASKS.md by id: 'x' done, '!' failed or stuck, ' ' open
function Get-TaskStates {
    $states = @{}
    foreach ($line in Get-Content "TASKS.md") {
        if ($line -match '^\s*- \[(x| |!)\].*?\*\*(T\d+)\b') { $states[$Matches[2]] = $Matches[1] }
    }
    return $states
}

function Mark-TaskStuck([string]$taskText) {
    $lines = Get-Content "TASKS.md"
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^\s*- \[ \]' -and $lines[$i].Contains($taskText)) {
            $lines[$i] = $lines[$i] -replace '- \[ \]', '- [!] STUCK (runner: no progress after repeated runs)'
            break
        }
    }
    Set-Content -Path "TASKS.md" -Value $lines -Encoding UTF8
    Add-Content -Path "NIGHT_REPORT.md" -Value "`n- Runner marked as STUCK after $MaxStuckRuns runs without progress: $taskText"
    git add TASKS.md NIGHT_REPORT.md | Out-Null
    git commit -m "night: runner marked stuck task" | Out-Null
}

# Returns a [datetime] to wait until if the output shows a usage limit, otherwise $null
function Get-LimitResetTime([string]$text) {
    if ($text -notmatch '(?i)(usage limit|limit reached|rate limit|hour limit|out of (extra )?usage)') { return $null }

    # Format A: "...limit reached|1765245600" (unix seconds)
    if ($text -match '\|(\d{10})\b') {
        return [DateTimeOffset]::FromUnixTimeSeconds([int64]$Matches[1]).LocalDateTime
    }
    # Format B: "resets 3am", "resets at 3:30 pm"
    if ($text -match '(?i)resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)') {
        $h = [int]$Matches[1]; $min = if ($Matches[2]) { [int]$Matches[2] } else { 0 }
        $ampm = $Matches[3].ToLower()
        if ($ampm -eq 'pm' -and $h -lt 12) { $h += 12 }
        if ($ampm -eq 'am' -and $h -eq 12) { $h = 0 }
        $t = [datetime]::Today.AddHours($h).AddMinutes($min)
        if ($t -le (Get-Date)) { $t = $t.AddDays(1) }
        return $t
    }
    # Limit detected but no readable time: caller backs off
    return [datetime]::MinValue
}

# ---- Main loop ----
$startStates = Get-TaskStates   # to report what this run changed
$prompt = @"
Read TASKS.md and follow its 'Rules for every run' exactly.
Take the first task marked '- [ ]', implement it, then run its Check command.
Only if the check passes: mark it [x], append results to NIGHT_REPORT.md, and git commit.
If it fails 3 times, mark it [!] with the reason in NIGHT_REPORT.md and stop.
Do only one task in this run.
This machine (from 'python tools/setup_env.py --check'): $machineLine
Use its VRAM budget, and name its machine id with every number you write to NIGHT_REPORT.md.
"@

$allowed = "Read,Edit,Write,Glob,Grep,Bash(python:*),Bash(pip:*),Bash(pytest:*),Bash(ffmpeg:*),Bash(ffprobe:*),Bash(nvidia-smi),Bash(git clone:*),Bash(git status:*),Bash(git add:*),Bash(git commit:*),Bash(git diff:*),Bash(git log:*)"

$lastTask = $null
$sameTaskRuns = 0
$unknownLimitBackoff = 30   # minutes, doubles to 60 max

while ((Get-Date) -lt $stopTime) {
    $task = Get-FirstOpenTask
    if (-not $task) { Log "No open tasks left. Finished."; break }

    if ($task -eq $lastTask) { $sameTaskRuns++ } else { $sameTaskRuns = 1; $lastTask = $task }
    if ($sameTaskRuns -gt $MaxStuckRuns) {
        Log "Task stuck after $MaxStuckRuns runs, marking [!]: $task"
        Mark-TaskStuck $task
        continue
    }

    # Per-task model and effort: a tag such as `model=sonnet effort=high` on the task's line in TASKS.md.
    # Either part may be left out; what is missing comes from -Model / -Effort.
    $runModel, $runEffort = Get-TaskModel $task

    $runLog = "logs\run-$(Get-Date -Format yyyyMMdd-HHmmss).log"
    $shownModel = if ($runModel) { $runModel } else { "default" }
    $shownEffort = if ($runEffort) { $runEffort } else { "default" }
    Log "Run $sameTaskRuns for task: $task  (model: $shownModel, effort: $shownEffort, log: $runLog)"

    $claudeArgs = @("-p", $prompt, "--allowedTools", $allowed, "--permission-mode", "acceptEdits")
    if ($runModel) { $claudeArgs += @("--model", $runModel) }
    if ($runEffort) { $claudeArgs += @("--effort", $runEffort) }

    $out = & claude @claudeArgs 2>&1 | Out-String
    $exit = $LASTEXITCODE
    Set-Content -Path $runLog -Value $out -Encoding UTF8
    Log "claude exited with code $exit"

    # ---- Usage limit handling ----
    # A limit stop is a failed run, or a run whose last line is a limit message (in case a CLI version exits 0).
    # The whole output of a finished run is not searched: its summary may itself mention "usage limit".
    $lastLine = (($out -split "`r?`n") | Where-Object { $_.Trim() } | Select-Object -Last 1)
    $limitLine = $lastLine -and $lastLine.Length -lt 300 -and $lastLine -match '(?i)(hit your .*limit|usage limit|limit reached|out of (extra )?usage)'
    $reset = if ($exit -ne 0) { Get-LimitResetTime $out } elseif ($limitLine) { Get-LimitResetTime $lastLine } else { $null }
    if ($reset -ne $null) {
        if ($reset -eq [datetime]::MinValue) {
            $reset = (Get-Date).AddMinutes($unknownLimitBackoff)
            Log "Usage limit hit, reset time not readable. Backing off $unknownLimitBackoff min."
            $unknownLimitBackoff = [Math]::Min($unknownLimitBackoff * 2, 60)
        } else {
            $reset = $reset.AddMinutes(2)
            $unknownLimitBackoff = 30
            Log "Usage limit hit. Resets at $reset."
        }
        # A limit stop is not the task's fault: don't count it towards 'stuck'
        $sameTaskRuns = [Math]::Max(0, $sameTaskRuns - 1)

        if ($reset -ge $stopTime) { Log "Reset ($reset) is after stop time ($stopTime). Ending the night."; break }

        while ((Get-Date) -lt $reset) {
            $left = [int]($reset - (Get-Date)).TotalMinutes
            Write-Host ("  waiting for usage reset... {0} min left" -f $left)
            Start-Sleep -Seconds ([Math]::Min(300, [Math]::Max(5, ($reset - (Get-Date)).TotalSeconds)))
        }
        continue
    }

    # ---- Other failures: short pause, then retry (stuck counter protects us) ----
    if ($exit -ne 0) {
        Log "Non-limit failure. Waiting 2 min before retry."
        Start-Sleep -Seconds 120
    } else {
        Start-Sleep -Seconds 10
    }
}

[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
# Summary: what changed in this run first, then the totals in TASKS.md (which include earlier runs)
$endStates = Get-TaskStates
$doneNow   = @($endStates.Keys | Where-Object { $endStates[$_] -eq 'x' -and $startStates[$_] -ne 'x' } | Sort-Object { [int]$_.Substring(1) })
$failedNow = @($endStates.Keys | Where-Object { $endStates[$_] -eq '!' -and $startStates[$_] -ne '!' } | Sort-Object { [int]$_.Substring(1) })
$failedAll = @($endStates.Keys | Where-Object { $endStates[$_] -eq '!' } | Sort-Object { [int]$_.Substring(1) })
$openAll   = @($endStates.Keys | Where-Object { $endStates[$_] -eq ' ' } | Sort-Object { [int]$_.Substring(1) })
$doneAll   = @($endStates.Keys | Where-Object { $endStates[$_] -eq 'x' }).Count
function Format-Ids($ids) { if ($ids.Count) { " (" + ($ids -join ", ") + ")" } else { "" } }
Log ("Night run ended. This run: done $($doneNow.Count)$(Format-Ids $doneNow), failed/stuck $($failedNow.Count)$(Format-Ids $failedNow). " +
     "Still open: $($openAll.Count)$(Format-Ids $openAll). " +
     "All tasks in TASKS.md: done $doneAll, failed/stuck $($failedAll.Count)$(Format-Ids $failedAll).")
