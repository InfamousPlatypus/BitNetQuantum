<#
Create a local Python virtual environment named .venv and install requirements.txt.

Usage (PowerShell):
    .\scripts\create_venv.ps1
#>
$ErrorActionPreference = 'Stop'
$venv = Join-Path $PSScriptRoot '..\.venv'
python -m venv $venv
Write-Host "Created venv at $venv"
& $venv\Scripts\python.exe -m pip install --upgrade pip
& $venv\Scripts\python.exe -m pip install -r (Join-Path $PSScriptRoot '..\requirements.txt')
Write-Host "Installed requirements into $venv"
