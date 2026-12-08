# night-run.ps1  —— 在独立的 clone 和分支上运行
$repo = "D:\work\acestudioml-lipsync"
Set-Location $repo
New-Item -ItemType Directory -Force logs | Out-Null
$end = (Get-Date).Date.AddDays(1).AddHours(7)   # 明早 7 点停

while ((Get-Date) -lt $end) {
  if (-not (Select-String -Path TASKS.md -Pattern '- \[ \]' -Quiet)) { break }
  $log = "logs\run-$(Get-Date -Format yyyyMMdd-HHmm).log"
  claude -p "Read TASKS.md. Take the first unchecked task, implement it, then run its Check command. Only if the check passes: mark it [x], append results to NIGHT_REPORT.md, and git commit. If it fails 3 times, mark it [!] with the reason and move on." `
    --allowedTools "Read,Edit,Write,Bash(python:*),Bash(pip:*),Bash(pytest:*),Bash(nvidia-smi),Bash(git add:*),Bash(git commit:*)" `
    --permission-mode acceptEdits *>> $log
  Start-Sleep -Seconds 300   # 用量额度用完时等一会儿再试
}