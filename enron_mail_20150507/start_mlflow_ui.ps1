# Start MLflow UI against the same sqlite DB the API writes to.
$AppRoot = $PSScriptRoot
$DbPath = Join-Path $AppRoot "mlflow.db"
$DbUri = "sqlite:///" + ($DbPath -replace '\\', '/')

Write-Host "MLflow backend store: $DbUri"
if (-not (Test-Path $DbPath)) {
    Write-Warning "mlflow.db not found yet. Start the API and hit an endpoint first."
}

Set-Location $AppRoot
mlflow ui --backend-store-uri $DbUri --port 5001
