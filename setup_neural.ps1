param([switch]$Cuda)

$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot '.neural'
$source = Join-Path $runtime 'seed-vc'
$python = Join-Path $runtime 'venv\Scripts\python.exe'
$revision = '58d0ca372cc76f60a798d9f84611f053f9029f3a'

function Invoke-SetupCommand {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $source '.git'))) {
    New-Item -Path $runtime -ItemType Directory -Force | Out-Null
    Invoke-SetupCommand git @('clone', '--no-checkout', 'https://github.com/jiaheguo521/seed-vc-realtime.git', $source)
}
$head = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $revision -or -not (Test-Path -LiteralPath (Join-Path $source 'realtime_vc_engine.py'))) {
    Invoke-SetupCommand git @('-C', $source, 'fetch', '--depth', '1', 'origin', $revision)
    Invoke-SetupCommand git @('-C', $source, 'checkout', '--detach', $revision)
}
$patch = Join-Path $PSScriptRoot 'seed_cpu.patch'
& git -C $source diff --quiet -- realtime_vc_engine.py
if ($LASTEXITCODE -eq 0) {
    Invoke-SetupCommand git @('-C', $source, 'apply', $patch)
} else {
    Invoke-SetupCommand git @('-C', $source, 'apply', '--reverse', '--check', $patch)
}
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-SetupCommand py @('-3.10', '-m', 'venv', (Join-Path $runtime 'venv'))
}
$packages = Get-Content -LiteralPath (Join-Path $source 'requirements.txt') |
    Where-Object { $_ -and $_ -notmatch '^(--|torch|FreeSimpleGUI|huggingface-hub)' }
Invoke-SetupCommand $python @('-m', 'pip', 'install', '--upgrade', 'pip')
if ($Cuda) {
    Invoke-SetupCommand $python @('-m', 'pip', 'install', 'torch==2.8.0+cu126', 'torchaudio==2.8.0+cu126',
        '--extra-index-url', 'https://download.pytorch.org/whl/cu126')
} else {
    Invoke-SetupCommand $python @('-m', 'pip', 'install', 'torch==2.8.0', 'torchaudio==2.8.0')
}
Invoke-SetupCommand $python (@('-m', 'pip', 'install', '--prefer-binary',
    'huggingface-hub>=0.28.1,<1', 'accelerate==1.2.1') + $packages)
$check = if ($Cuda) {
    'import torch, torchaudio, librosa; print(torch.__version__); print(torch.ones(1).cuda())'
} else {
    'import torch, torchaudio, librosa; print(torch.__version__)'
}
Invoke-SetupCommand $python @('-c', $check)
