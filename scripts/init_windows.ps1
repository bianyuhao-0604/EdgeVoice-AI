[CmdletBinding()]
param(
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = (Get-Command $PythonExecutable -ErrorAction Stop).Source
& $Python -c "import sys; assert sys.version_info[:2] == (3, 11), 'Python 3.11 is required, found ' + sys.version"
if ($LASTEXITCODE -ne 0) { throw "Python 3.11 validation failed" }

$Venv = Join-Path $Root ".venv-windows"
$VenvPython = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv-windows" }
}

$PipArgs = @("--timeout", "120", "--retries", "5")
& $VenvPython -m pip install @PipArgs --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "Failed to update virtual environment tooling" }
& $VenvPython -m pip install @PipArgs -r (Join-Path $Root "requirements\windows.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install base requirements" }
& $VenvPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
& $VenvPython (Join-Path $Root "scripts\check_environment.py") --output (Join-Path $Root "logs\environment-windows.json")
if ($LASTEXITCODE -ne 0) { throw "Environment check failed" }

Write-Host "EdgeVoice-AI Windows environment is ready: $Venv"
