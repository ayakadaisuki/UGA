# Build the application with the project's Python environment; see artifacts/build-portable.log.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Create .venv and install requirements-windows.txt and requirements-build.txt first.' }
& $pythonExe (Join-Path $PSScriptRoot 'build_harness.py')
exit $LASTEXITCODE
