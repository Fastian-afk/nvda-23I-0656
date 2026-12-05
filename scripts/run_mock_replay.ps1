param(
    [int]$WaitSeconds = 16
)

$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..")

Remove-Item state -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item evidence/replay -Recurse -Force -ErrorAction SilentlyContinue

$env:DATA_MODE = "replay"
$env:MARKET_API_URL = "http://127.0.0.1:8001"
$env:MARKET_API_TOKEN = "mock-token"
$env:EVIDENCE_PATH = "evidence/replay"

$mock = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m src.mock_server" -PassThru
$replay = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn src.api.main:app --host 127.0.0.1 --port 8002" -PassThru

try {
    Start-Sleep -Seconds $WaitSeconds
    $status = Invoke-RestMethod "http://127.0.0.1:8002/agent/status"
    $latest = Invoke-RestMethod "http://127.0.0.1:8002/prediction/latest"
    $status | ConvertTo-Json -Compress
    $latest | ConvertTo-Json -Compress
} finally {
    Stop-Process -Id $mock.Id -Force
    Stop-Process -Id $replay.Id -Force
}
