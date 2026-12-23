[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Tag = "b5907"
$Commit = "5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec"
$Archive = "whisper-bin-win-cuda-12.4.0-x64.zip"
$ExpectedSha256 = "34F872CE724CA1FF0A4AFCA481853E5EE74250F8CB22153E499F953562846039"
$ExpectedSize = 735571214
$DownloadPrefix = if ($env:WHISPER_DOWNLOAD_PREFIX) { $env:WHISPER_DOWNLOAD_PREFIX } else { "https://github.com" }
$Tools = Join-Path $Root ".tools"
$Source = Join-Path $Tools "whisper.cpp"
$Target = Join-Path $Tools "whisper-bin\whisper-b5907-cuda"

if (-not [Environment]::Is64BitOperatingSystem) { throw "The prebuilt package requires 64-bit Windows" }
New-Item -ItemType Directory -Force -Path (Join-Path $Tools "downloads"), (Join-Path $Tools "whisper-bin") | Out-Null
if (-not (Test-Path (Join-Path $Source ".git"))) {
    & git clone --depth 1 --branch $Tag https://github.com/ggml-org/whisper.cpp.git $Source
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone whisper.cpp" }
}
$ActualCommit = (& git -C $Source rev-parse HEAD).Trim()
if ($ActualCommit -ne $Commit) { throw "Unexpected whisper.cpp commit: $ActualCommit" }

$ArchivePath = Join-Path $Tools "downloads\$Archive"
$Python = Join-Path $Root ".venv-windows\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Project Windows virtual environment not found: $Python" }
& $Python (Join-Path $Root "scripts\download_github_asset.py") `
    --url "$DownloadPrefix/ggml-org/whisper.cpp/releases/download/$Tag/$Archive" `
    --output $ArchivePath `
    --sha256 $ExpectedSha256 `
    --expected-size $ExpectedSize
if ($LASTEXITCODE -ne 0) { throw "Failed to download whisper.cpp package" }
if ((Get-FileHash -Algorithm SHA256 $ArchivePath).Hash -ne $ExpectedSha256) { throw "whisper.cpp package SHA-256 mismatch" }
New-Item -ItemType Directory -Force -Path $Target | Out-Null
Expand-Archive -Path $ArchivePath -DestinationPath $Target -Force
$Cli = Get-ChildItem -Path $Target -Filter "whisper-cli.exe" -Recurse | Select-Object -First 1
if ($null -eq $Cli) { throw "whisper-cli.exe was not found in the package" }
if ($Cli.DirectoryName -ne $Target) {
    Get-ChildItem -Path $Cli.DirectoryName | Move-Item -Destination $Target -Force
}

Write-Host "whisper.cpp $Tag CUDA ready in $Target"
