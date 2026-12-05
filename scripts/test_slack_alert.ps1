param(
    [string]$EnvFile = ".env"
)

$ErrorActionPreference = "Stop"

if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]*)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1].Trim(), $Matches[2].Trim('"'), "Process")
        }
    }
}

$url = [Environment]::GetEnvironmentVariable("SLACK_WEBHOOK_URL", "Process")
if ([string]::IsNullOrWhiteSpace($url)) {
    Write-Error "SLACK_WEBHOOK_URL is missing. Add it to .env locally; no webhook was sent."
    exit 2
}

$payload = @{
    text = "[NVDA MLOps] Test alert - $(Get-Date -Format o)"
} | ConvertTo-Json -Compress

try {
    $response = Invoke-RestMethod -Uri $url -Method Post -ContentType "application/json" -Body $payload
    Write-Host "Slack test notification delivered successfully."
    exit 0
} catch {
    Write-Host "Slack test notification failed: $($_.Exception.Message)"
    exit 1
}
