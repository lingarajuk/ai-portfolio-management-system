$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $scriptPath '.venv\Scripts\python.exe'
$sitePackages = Join-Path $scriptPath '.venv\Lib\site-packages'

if (-Not (Test-Path $venvPython)) {
    Write-Error "Virtual environment Python not found at $venvPython"
    exit 1
}

$env:PYTHONPATH = $sitePackages
& $venvPython -m pytest -q
