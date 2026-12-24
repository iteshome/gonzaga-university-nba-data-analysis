# Launch Gonzaga NBA Sideline iPad & GM Workbench (FastAPI + React)
Set-Location $PSScriptRoot
$py = "$env:LOCALAPPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
if (-not (Test-Path $py)) {
    $py = (Get-Command python -ErrorAction Stop).Source
}
$env:PYTHONPATH = "$PSScriptRoot\.venv\Lib\site-packages;$PSScriptRoot"
Write-Host "Starting Gonzaga NBA Sideline & GM Workbench on http://127.0.0.1:8000 (LAN accessible on port 8000)..."
& $py -m uvicorn api.main:app --host 0.0.0.0 --port 8000
