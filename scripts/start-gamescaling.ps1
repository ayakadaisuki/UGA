# Start only the local inference service; keep this terminal open, Ctrl+C to stop.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root 'tools/llama.cpp-b12843/llama-server.exe'
$model = Join-Path $root 'models/GameScaling-2B-S3.Q8_0.gguf'
$vision = Join-Path $root 'models/GameScaling-2B-S3.mmproj-Q8_0.gguf'
$template = Join-Path $root 'models/GameScaling-2B-S3-metadata/chat_template.jinja'
foreach ($path in @($server,$model,$vision,$template)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing preflight asset: $path" }
}
& $server -m $model --mmproj $vision --alias GameScaling-2B-S3 --chat-template-file $template --host 127.0.0.1 --port 18080 -c 8192 -ngl 99 -np 1 --jinja --offline --no-webui --log-disable
exit $LASTEXITCODE
