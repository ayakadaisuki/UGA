<#
.SYNOPSIS
    UGA 临时测试启动脚本（自动发现《原神》窗口 + 检查本地 Basalt Qwen4 + 启动自主决策与 BGI 状态遮罩）
.NOTES
    运行中随时按 F8 可立即安全中止并释放全部按键。
#>
param(
    [string]$Target = "",
    [int]$MaxSteps = 300,
    [string]$OverallGoal = "完成任务《不可使一切江河干涸》",
    [string]$StageGoal = "利用荧光的束流激活台座",
    [string]$ObjectiveFile = "F:\UGA\guides\qwen4-inexhaustible-rivers.txt",
    [switch]$NoOverlay,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$UgaRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $UgaRoot
$Py = Join-Path $UgaRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Host "[ERROR] 未找到虚拟环境 Python: $Py" -ForegroundColor Red
    exit 1
}

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  UGA 本地 Qwen4 自主测试启动器 (按 F8 随时中止)" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# 1. 检查本地 Basalt 8090 服务（未启动时自动拉起）
try {
    $models = Invoke-RestMethod -Uri "http://127.0.0.1:8090/v1/models" -TimeoutSec 3
    $modelIds = ($models.data.id -join ", ")
    Write-Host "[OK] Basalt 服务在线: $modelIds" -ForegroundColor Green
} catch {
    Write-Host "[INFO] 本地 Basalt (127.0.0.1:8090) 未响应，正在尝试启动..." -ForegroundColor Yellow
    & $Py "scripts\uga_basalt_service.py" start
    Start-Sleep -Seconds 3
    try {
        $models = Invoke-RestMethod -Uri "http://127.0.0.1:8090/v1/models" -TimeoutSec 5
        Write-Host "[OK] Basalt 启动成功: $(($models.data.id -join ', '))" -ForegroundColor Green
    } catch {
        Write-Host "[ERROR] Basalt 启动失败，请检查 configs\basalt-qwen4-local.json" -ForegroundColor Red
        exit 1
    }
}

# 2. 自动查找《原神》窗口 PID:HWND（若未通过 -Target 手动指定）
if ([string]::IsNullOrWhiteSpace($Target)) {
    $detectCode = "from uga.windows import WindowsDesktop; hits = [w for w in WindowsDesktop().windows() if any(k in (w.title or '') for k in ('原神', 'Genshin Impact'))]; print(f'{hits[0].ref.pid}:0x{hits[0].ref.hwnd:x}' if hits else '')"
    $detected = & $Py -c $detectCode
    $Target = ($detected | Select-Object -First 1)
    if ($Target) { $Target = $Target.Trim() }
    if ([string]::IsNullOrWhiteSpace($Target)) {
        Write-Host "[ERROR] 未检测到运行中的《原神》窗口，请先启动游戏并保持窗口非最小化。" -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] 自动匹配《原神》窗口: $Target" -ForegroundColor Green
} else {
    Write-Host "[OK] 使用指定目标窗口: $Target" -ForegroundColor Green
}

# 3. 清理可能残留的旧遮罩或代理进程
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match 'python' -and ($_.CommandLine -match 'uga\.qwen4_agent|uga\.status_overlay')
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

# 4. 组装启动参数并运行
$argsList = @(
    "-m", "uga.qwen4_agent",
    "--target", $Target,
    "--max-steps", "$MaxSteps",
    "--overall-goal", $OverallGoal,
    "--stage-goal", $StageGoal,
    "--objective-file", $ObjectiveFile
)
if (-not $DryRun) {
    $argsList += @("--execute", "--focus-once")
}
if (-not $NoOverlay) {
    $argsList += "--overlay"
}

Write-Host "[RUN] 启动 Qwen4 自主智能体（程序姿态识别 + 小地图实时攻略定位 + 自动传送 + BGI 遮罩）..." -ForegroundColor Cyan
Write-Host "[TIP] 运行中随时按 F8 可立即中止。" -ForegroundColor DarkGray
& $Py @argsList
Write-Host "[DONE] 测试运行已结束 (ExitCode=$LASTEXITCODE)。" -ForegroundColor Yellow