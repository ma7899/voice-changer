# Installs the MeanVC2 neural voice engine (CPU by default) into .neural\meanvc2.
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_meanvc2.ps1          # CPU (recommended)
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_meanvc2.ps1 -Cuda    # NVIDIA GPU build
# Re-running is safe: finished steps are skipped and interrupted downloads resume.
# Set VOICE_MORPH_MEANVC2_HOME to install somewhere else (e.g. a short path such as C:\vm).
param([switch]$Cuda)

$ErrorActionPreference = 'Stop'
$home_ = if ($env:VOICE_MORPH_MEANVC2_HOME) { $env:VOICE_MORPH_MEANVC2_HOME } else { Join-Path $PSScriptRoot '.neural\meanvc2' }
$source = Join-Path $home_ 'src'
$venv = Join-Path $home_ 'venv'
$python = Join-Path $venv 'Scripts\python.exe'
$revision = '13acf84c1bf135ea5edad9c245b345289b06b33e'   # ASLP-lab/MeanVC2, tested

function Invoke-Step {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE." }
}

New-Item -Path $home_ -ItemType Directory -Force | Out-Null
Write-Host "MeanVC2 runtime folder: $home_"

# 1. Pinned upstream source (inference code only is used)
if (-not (Test-Path -LiteralPath (Join-Path $source '.git'))) {
    Invoke-Step git @('clone', '--filter=blob:none', '--no-checkout', 'https://github.com/ASLP-lab/MeanVC2.git', $source)
}
$head = & git -C $source rev-parse HEAD 2>$null
if ($head -ne $revision) {
    Invoke-Step git @('-C', $source, 'fetch', '--filter=blob:none', 'origin', $revision)
    Invoke-Step git @('-C', $source, 'checkout', '--detach', $revision)
}

# 2. Python environment (3.12 or 3.11; MeanVC2 targets 3.11)
if (-not (Test-Path -LiteralPath $python)) {
    $made = $false
    foreach ($v in @('-3.12', '-3.11')) {
        & py $v -m venv $venv 2>$null
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $python)) { $made = $true; break }
    }
    if (-not $made) { throw 'Python 3.12 or 3.11 is required (python.org, tick "Add to PATH").' }
}
Invoke-Step $python @('-m', 'pip', 'install', '--upgrade', 'pip')
$index = if ($Cuda) { 'https://download.pytorch.org/whl/cu121' } else { 'https://download.pytorch.org/whl/cpu' }
Invoke-Step $python @('-m', 'pip', 'install', 'torch==2.5.1', 'torchaudio==2.5.1', '--index-url', $index)
Invoke-Step $python @('-m', 'pip', 'install', '-r', (Join-Path $PSScriptRoot 'requirements-meanvc2.txt'))

# 3. Models (pinned + checksummed, resumable), WavLM config, ONNX export and self-test
$env:VOICE_MORPH_MEANVC2_HOME = $home_
Invoke-Step $python @((Join-Path $PSScriptRoot 'meanvc_setup.py'))

Write-Host ''
Write-Host 'Next: prepare character voices with'
Write-Host '  .\.venv\Scripts\python.exe prepare_voice_pack.py --representative    (8 heroes, a few minutes)'
Write-Host '  .\.venv\Scripts\python.exe prepare_voice_pack.py                     (all heroes, once)'
