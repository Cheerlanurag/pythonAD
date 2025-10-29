<#!
Start all portfolio apps in separate PowerShell windows.

Usage:
  powershell -ExecutionPolicy Bypass -File .\start_all.ps1
  # then open the printed URLs

This script prefers Python 3.11 if present, falls back to "python".
#>

param(
  [int]$PdfPort = 8501,
  [int]$SalesPort = 8502,
  [int]$ChurnPort = 8504,
  [int]$SentPort = 8505,
  [int]$AnomPort = 8506
)

$ErrorActionPreference = 'Stop'
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)

function Resolve-Python {
  $py311 = "C:\Users\anura\AppData\Local\Programs\Python\Python311\python.exe"
  if (Test-Path $py311) { return $py311 }
  return "python"
}

function Start-App {
  param(
    [string]$Title,
    [string]$AppPath,
    [int]$Port
  )
  $py = Resolve-Python
  $full = Join-Path -Path (Get-Location) -ChildPath $AppPath
  if (-not (Test-Path $full)) { throw "App not found: $full" }
  $spaArgs = "-m streamlit run `"$full`" --server.address 127.0.0.1 --server.port $Port"
  Write-Host "Starting $Title on http://127.0.0.1:$Port" -ForegroundColor Cyan
  Start-Process -FilePath $py -ArgumentList $spaArgs -WorkingDirectory (Get-Location) -WindowStyle Normal -Verb RunAs
}

Start-App -Title "ChatGPT PDF Assistant" -AppPath "chatgpt_pdf_assistant\app.py" -Port $PdfPort
Start-App -Title "Sales Prediction Dashboard" -AppPath "sales_prediction_dashboard\app.py" -Port $SalesPort
Start-App -Title "Customer Churn Predictor" -AppPath "churn_predictor\app.py" -Port $ChurnPort
Start-App -Title "Sentiment Analyzer" -AppPath "sentiment_analyzer\app.py" -Port $SentPort
Start-App -Title "Anomaly Detection Dashboard" -AppPath "anomaly_detection_dashboard\app.py" -Port $AnomPort

Write-Host "\nOpen these links:" -ForegroundColor Green
Write-Host "  PDF Assistant:           http://127.0.0.1:$PdfPort"
Write-Host "  Sales Prediction:        http://127.0.0.1:$SalesPort"
Write-Host "  Customer Churn:          http://127.0.0.1:$ChurnPort"
Write-Host "  Sentiment Analyzer:      http://127.0.0.1:$SentPort"
Write-Host "  Anomaly Detection:       http://127.0.0.1:$AnomPort"
