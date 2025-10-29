<#!
Start the ChatGPT PDF Assistant (Streamlit) on a fixed port.

Usage:
  powershell -ExecutionPolicy Bypass -File .\chatgpt_pdf_assistant\start.ps1
#>

param(
  [int]$Port = 8501,
  [string]$Address = '127.0.0.1'
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path  # ...\chatgpt_pdf_assistant
$root = Split-Path -Parent $here                         # repo root
Set-Location -Path $root

function Resolve-Python {
  $py311 = "C:\Users\anura\AppData\Local\Programs\Python\Python311\python.exe"
  if (Test-Path $py311) { return $py311 }
  return "python"
}

function Install-Req {
  param([string]$ReqPath)
  if (Test-Path $ReqPath) {
    Write-Host ("Installing requirements from {0}..." -f $ReqPath) -ForegroundColor DarkCyan
    & $py -m pip install -r $ReqPath | Out-Host
  }
}

$env:NO_PROXY = "127.0.0.1,localhost"
$py = Resolve-Python
$app = Join-Path $here 'app.py'
if (-not (Test-Path $app)) { throw "App not found: $app" }

# Ensure dependencies for stability
Install-Req -ReqPath (Join-Path $root 'requirements.txt')
Install-Req -ReqPath (Join-Path $here 'requirements.txt')

Write-Host ("Starting ChatGPT PDF Assistant on http://{0}:{1}" -f $Address, $Port) -ForegroundColor Cyan
& $py -m streamlit run $app --server.address $Address --server.port $Port
