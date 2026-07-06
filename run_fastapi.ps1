$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$env:PYTHONPATH = Join-Path $ProjectDir ".deps"
$env:HF_HOME = Join-Path $ProjectDir ".hf-cache"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:TEMP = Join-Path $ProjectDir ".tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP

python chatterbox_fastapi.py
