# Start only the local 9B inference service; keep this terminal open, Ctrl+C to stop.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root 'tools/llama.cpp-b12843/llama-server.exe'
$model = Join-Path $root 'models/GameScaling-9B-S3-GGUF/GameScaling-9B-S3.Q5_K_M.gguf'
$vision = Join-Path $root 'models/GameScaling-9B-S3-GGUF/GameScaling-9B-S3.mmproj-Q8_0.gguf'
$template = Join-Path $root 'models/GameScaling-9B-S3-GGUF/chat_template.jinja'
foreach ($path in @($server,$model,$vision,$template)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing preflight asset: $path" }
}
& $server -m $model --mmproj $vision --alias GameScaling-9B-S3 --chat-template-file $template --host 127.0.0.1 --port 18081 -c 8192 -ngl 99 -np 1 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --offline --no-webui --log-disable
exit $LASTEXITCODE