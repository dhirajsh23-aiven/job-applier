Set-Location "D:\Project\job-applier"
& ".\.venv\Scripts\Activate.ps1"

$clipText = Get-Clipboard -Raw
if ([string]::IsNullOrWhiteSpace($clipText) -or $clipText.Trim().Length -lt 30) {
    Write-Host "`n[ERROR] Clipboard is empty or too short." -ForegroundColor Red
    Write-Host "Copy a job description or URL first (Ctrl+C), then double-click 'Apply From Clipboard.bat'."
    exit 1
}

$trimmed = $clipText.Trim()

# Compute SHA-256 hash of clipboard text so double-clicking twice never creates duplicate drafts
$sha = [System.BitConverter]::ToString(
    [System.Security.Cryptography.SHA256]::Create().ComputeHash([System.Text.Encoding]::UTF8.GetBytes($trimmed))
).Replace("-", "")
$hashLog = "D:\Project\job-applier\.clip_hashes.txt"
if ((Test-Path $hashLog) -and ((Get-Content $hashLog) -contains $sha)) {
    Write-Host "`n[SKIPPED] This exact job post/URL was already processed earlier." -ForegroundColor Yellow
    exit 0
}

if ($trimmed -match '^https?://\S+$') {
    $targetUrl = $trimmed
    Write-Host "Detected URL from clipboard: $targetUrl" -ForegroundColor Cyan
} else {
    New-Item -ItemType Directory -Path "jobs" -Force | Out-Null
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobFile = "D:\Project\job-applier\jobs\clip_$timestamp.txt"
    [System.IO.File]::WriteAllText($jobFile, $trimmed, (New-Object System.Text.UTF8Encoding($false)))
    $targetUrl = "file:///D:/Project/job-applier/jobs/clip_$timestamp.txt"
    Write-Host "Saved clipboard job post to: $jobFile" -ForegroundColor Cyan
}

# Log to links.txt for history, but pass ONLY the single new link to main.py
Add-Content -Path "links.txt" -Value "`n$targetUrl" -Encoding UTF8
$singleRunFile = "D:\Project\job-applier\.current_clip_link.txt"
[System.IO.File]::WriteAllText($singleRunFile, "$targetUrl`n", (New-Object System.Text.UTF8Encoding($false)))

python main.py --links $singleRunFile --min-score 70
if ($LASTEXITCODE -eq 0) {
    Add-Content -Path $hashLog -Value $sha -Encoding ASCII
}
