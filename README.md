# Universal Game Agent (UGA)

> **最新开发进度总览（2026-12-21）**：详见 [docs/UGA-开发进度总览-20261221.md](docs/UGA-开发进度总览-20261221.md) · 项目架构与代理约定见 [AGENTS.md](AGENTS.md) · 最近实机阶段总结见 [docs/handoff/UGA-阶段总结-20261215.md](docs/handoff/UGA-阶段总结-20261215.md) 与 [docs/handoff/UGA-交接报告-20261215-1600.md](docs/handoff/UGA-交接报告-20261215-1600.md)。
>
> 当前已落地「API 大模型总指挥 + 原生 Lumine2 执行层 + 共享 MCP / 20 档命名镜头 + 任务追踪 / 统一知识库 / 地图传送」与 UGA V2（Qwen4 本地推理 + 15 Hz 空中快环反射），开发按用户要求保持暂停状态。下方保留早期本地剧情 Harness 与各阶段历史说明。

---

## 本地剧情 Harness（早期基线）

**当前源码的交互入口是项目自带 GUI**（`python -m uga harness`），包含两个标签页：

- **原神 · 凯亚任务**：默认 `guide`，用于奥摩斯港开场「与凯亚对话」。本机 `bonsai-2-27b` 服务（6657）结合攻略提示和游戏内金色引导线选择移动，Harness 核对交互提示和对白后停止。`vision` 是不加载**寻路攻略**的对照（后续对白仍用分支关键词）。模型、llama.cpp、BetterGI 均外置；可复用已就绪服务或加载已有模型，不下载权重。
- **本地练习与回归**：包括会向自有独立游戏窗口发键的「启动练习并自动过剧情」，以及不发键的「离线像素回归」。两者均不依赖模型服务。

**验收范围**：Lantern Post／雾港来信已有完整自动寻路与故事流程的成功记录（见[本地验收记录](<docs/本地harness验收.md>)）。原神 `guide` 已在[凯亚光柱实测](<docs/凯亚光柱对白实测-20261130.md>)从外接操作者准备的 21 米起点，由本地模型走入光柱触发开场，停在首句；没有按 F 或继续对白。原始实机识别未识别匿名首句，修正已用实机帧离线复验。该成绩不包含传送到起点、完整路线或仅用游戏内指引的对照。

[详细验收与证据](<docs/本地harness验收.md>) · [源码桌面种子 7 报告](<artifacts/desktop-validation/lantern-avb5u12a/report.json>) · [便携版种子 42 报告](<artifacts/portable-validation/lantern-5sw0x7qt/report.json>) · [便携 GUI 回放](<artifacts/portable-gui-validation/replay.gif>)

## 攻略跟跑：本地 Qwen4（2026-12-10）

下一轮《不可使一切江河干涸》的跟跑测试使用本机 Basalt Qwen4，不需要启动 Lumine2。先运行 `python scripts/run_uga_qwen4.py --preflight`，再用 `--image` 或已核实的 `--target` 只读测试。查看[启动、调优实测与交接](<UGA-交接-Qwen4本地推理与异步跟跑-20261210.md>)、[跟跑命令](<docs/guide-follow.md>)与[未完成的 71 米断点](<artifacts/follow-validation-20261210/resume-at-wall-gap.json>)。此切换针对 `follow`，不替换上面的凯亚 GUI 场景。

## P28 视频跟跑：成功经验（2026-12-06）

已在主代理监督、两次真实战斗交接和分段恢复后，从登记神像路线走到地灵龛封印外侧，未执行开启。后续同路线测试先读[成功经验与复用规则](<docs/P28视频跟跑-成功经验-20261206.md>)；详细阶段与证据见[完整实测报告](<docs/P28全程跟跑与战斗恢复实测-20261206.md>)。

固定规则是：疑似战斗先松键看图，确认真实敌人后才按 BGI `0`；清场后停止并核实自动战斗空闲，重新定位、丢弃旧相机响应再恢复。早期两次误启保留为失败，树旁仍需接管；本轮不计为无人干预全程通过。

## 原神：初步乱视角模型寻箱（源码 CLI）

新增[运行记录与边界](<UGA-初步乱视角模型寻箱-20261201.md>)及[独立入口](<scripts/oasis_model_search.py>)：在已确认的绿洲起点随机化镜头，由视觉策略逐步选择通用转镜/短步动作，独立裁判验收正确未开箱的双帧松键停车。**本机 JSON 臂四次开发实测未到达（0/4），raw 臂一次未到达（0/1），隔离文件臂四次未到达（0/4，最近两轮首帧响应超时）；尚未完成实机自动寻箱闭环。** 模型只看当前游戏帧、可选同帧固定中心放大图、任务和自身动作历史；不接收坐标、路线、参考图或裁判纠偏。保留原生 HUD 标记，尚未验证无标记或跨地图；旧标定控制器 5/5 不计为模型寻箱成绩。

```powershell
.\.venv\Scripts\python.exe -B -m uga windows
# 默认只取一条模型提案，不发输入；使用当次 PID/HWND：
.\.venv\Scripts\python.exe -B -m scripts.oasis_model_search --target '当次PID:0xHWND'
# 独立重新传送、恢复大世界 HUD 后，显式允许随机转镜和模型短步：
.\.venv\Scripts\python.exe -B -m scripts.oasis_model_search --target '当次PID:0xHWND' --execute --steps 80 --seconds 780 --timeout 40
```

默认本机 Bonsai 服务为 `127.0.0.1:6657/v1`；可加 `--start-local-vision` 由入口启动并管理已有模型。`--backend gamescaling` 为独立本机 raw 动作实验臂；`--backend file --timeout 120` 发布当前帧文件请求，由父会话逐请求创建全新非 fork 视觉代理写回，不能独立运行成无人值守服务。JSON/file 可用 `--views full` 只提供当前全图，默认仍为 `concentric` 三图；manifest 记录实际模式。单图版本专项回归 75/75 通过；首次实机搜索前因游戏进程更换、BetterGI 桌面分身连接而暂停，尚无单图实机结果。各臂结果分别报告，文件臂的只读预演不算实机成功。多轮须同时指定 `--execute --reset --trials N`，自动地图尺度复位尚不稳定，失败即停。运行中按 F8 或切走游戏停止。动作白名单不提供 F、攻击、跳跃、冲刺、技能或拾取；本入口不负责开箱/奖励验收，也未集成进旧便携版或 GUI。逐次结果、失败分母、测试和证据以运行记录为准。

后台测试方面，已按授权尝试 BetterGI Windows 子会话，结果为 RDP 连接 516 超时；系统事件 17 报 `0x80070005`，开启 RDP 后仍无 3389 监听、无子会话，尚未验证截图/输入隔离，因此没有启动新的单图实机搜索。远程桌面已恢复原来的关闭状态，Hello 与防火墙保持基线，电脑控制已停止；[环境尝试与收尾证据](<artifacts/oasis-model-search/background-session-outcome-20261201.json>)及[详细记录](<UGA-初步乱视角模型寻箱-20261201.md>)已保存。尚不能宣称后台寻箱或真实自主走近已完成。

## 运行本地 GUI、CLI 与便携版

源码运行需要 Windows、带 Tk 的 Python 3.11 和依赖。本机已有环境可跳过安装；在项目目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -B -m uga harness --seed 7 --output-dir artifacts
```

GUI 启动后，在「原神 · 凯亚任务」选择导航模式与时长；分支仅对 `vision` 和 `compass` 有效。默认视觉服务为 `http://127.0.0.1:6657/v1`、模型 `bonsai-2-27b`、运行预算 600 秒，可调整。已有本地模型安装可由 GUI 自动加载。小游戏与像素回归位于「本地练习与回归」。**本轮 `guide` 尚未重建进旧便携版，测试请从源码启动。**

命令行直接运行独立游戏：
```powershell
.\.venv\Scripts\python.exe -B -m uga lantern --seed 7 --output-dir artifacts --execute
```

`harness` 支持 `--seed`（默认 `7`）、`--output-dir`（默认 `artifacts`）；`lantern` 另要求显式 `--execute`，其输入绑定本次新建的自有游戏窗口。原神输入使用独立的窗口绑定与停止检查。

已构建的便携版入口为 [UGA-Harness.exe](<dist/UGA-Harness/UGA-Harness.exe>)。分发或解压时必须保留**整个 `UGA-Harness` 文件夹**及其 `_internal` 等全部内容，解压到可写目录后再启动，不能只复制 EXE。直接双击 EXE，无需另外安装 Python，默认结果目录是 `%LOCALAPPDATA%\UGA-Harness\runs`。项目根目录的 [启动脚本](<UGA-Harness.cmd>)优先调用便携版，并将结果写入项目的 `artifacts`；找不到便携版时才回退到项目虚拟环境。

```powershell
.\dist\UGA-Harness\UGA-Harness.exe harness --seed 7 --output-dir artifacts
.\dist\UGA-Harness\UGA-Harness.exe lantern --seed 42 --output-dir artifacts --execute
```

## 已读取的本地验证结果

2026-11-30 留存的六次成功桌面运行（含重建后 CLI 与 GUI 复验）均为 `success: true`，并核对到全部五事件。步数是截图观察次数，输入数是报告中各类输入计数之和，不是游戏帧率。

| 入口 | 种子 | 观察／输入 | 用时 | 证据 |
|---|---:|---:|---:|---|
| 源码桌面 | 7 | 101／100 | 13.25 秒 | [报告](<artifacts/desktop-validation/lantern-avb5u12a/report.json>) |
| 源码桌面 | 8 | 116／115 | 15.31 秒 | [报告](<artifacts/desktop-validation/lantern-_g92or3m/report.json>) |
| 便携 CLI | 42 | 105／104 | 13.80 秒 | [报告](<artifacts/portable-validation/lantern-5sw0x7qt/report.json>) |
| 便携 GUI 按钮（较早构建） | 7 | 101／100 | 13.36 秒 | [报告副本](<artifacts/portable-gui-validation/report.json>) |
| 最终重建便携 CLI | 42 | 105／104 | 13.39 秒 | [报告](<artifacts/final-portable-validation/lantern-s7cyysz6/report.json>) |
| 最终重建便携 GUI 按钮 | 7 | 101／100 | 12.91 秒 | [报告](<artifacts/final-portable-gui/lantern-c28b_ncv/report.json>) · [界面](<artifacts/final-portable-panel.jpg>) |

取消和最小化测试分别在三次输入后以 `cancelled`／`target_inactive` 停止，均确认松键且未计成功，见[安全停止报告](<artifacts/desktop-safety/summary.json>)。较早构建的[回归日志](<artifacts/regression-final-20261130.log>)为 **220 passed + 1 skipped（221 total），21.760 秒**；更晚的[适配器回归日志](<artifacts/regression-adapter-review.log>)记录 **274 项测试、OK、25.784 秒**。这些是各自源码截面的单元／回归结果，不是凯亚通关次数，也不代表后续所有改动已完成最终重建复验。早期失败尝试保留在证据目录，不纳入上述六次自有游戏成功数。

### 本轮：按攻略前往凯亚（开场段）

1. 将中文客户端置于奥摩斯港邀约开场，并追踪「与凯亚对话」，保留默认 `V` 任务导航键。可先点击「只读预览当前任务」；游戏不在这个节点时勿启动 `guide`。运行期间不同时使用 BetterGI、其他脚本或手动输入。
2. GUI 选 `guide` → **按攻略前往凯亚**；或启动本机视觉服务后运行下面的 CLI。`guide` 将[地标提示](<data/kaeya_port_route.json>)与刷新后的客户端截图交给模型，不按录制路线回放。
3. `guide` 可接近地面任务光柱。若走入后游戏自动开启剧情，不要求「F 凯亚」；只在实际出现该交互提示且新帧复核一致时才会按一次 F。两种方式都必须看到对白才返回 `npc_dialogue_verified`，随后立即停止。`reached_npc` 仅表示已核验 F 提示；距离、光柱或任务码都不单独算成功。按 F8 或切走窗口即可停止。

```powershell
.\.venv\Scripts\python.exe -B -m uga windows
.\.venv\Scripts\python.exe -B -m uga pilot --target "当次PID:0xHWND" --navigation guide --execute --focus-once --steps 180 --seconds 1200
```

不加 `--execute` 不发输入；`--observation-only` 连模型也不调用。以下是此前不带寻路攻略的历史实测，不计入 `guide` 的成绩。

早期 BetterGI 传送后留存目标 165 m 的画面，主代理又辅助准备到 124 m；两段均不属于视觉自主寻路成绩。早期 compass／9B 的[五次 W 运行](<artifacts/kaeya-live-20261130/autopilot/pilot-h5thrbrl/report.json>)为 118→116 m、`no_distance_progress`，不能误称为 round4 的 `visual-first`。

round4 的四次视觉 run 分别发送 25、29、28、35 条命令。其中 [visual-third](<artifacts/kaeya-round4/visual-third/pilot-tifgv1nh/report.json>)从 117 m 到末次 101 m、曾读到 98 m；[visual-survey](<artifacts/kaeya-round4/visual-survey/pilot-_m7esdxf/report.json>)从 101 m 到 95 m。round5 截至 `vision-five` 共五次：2／7／1／1／1 条输入；[vision-two](<artifacts/kaeya-round5/vision-two/report.json>)94→89 m，发送两次环视转向后连续 unknown；其余四次因 `target_inactive` 提前停止。`vision-five` 的[停止时前台记录](<artifacts/kaeya-round5/vision-five/foreground-at-stop.json>)显示 WorkBuddy、修饰键均未按下，该证据不倒推其他 run 的前台程序。报告中的 9／8／12 m 不连续读数不采为到达成绩。所有 run 均未验证 NPC、对白转场或结局，详见[逐次视觉实测记录](<docs/凯亚视觉导航实测-20261130.md>)与[早期实机记录](<docs/凯亚实测报告-20261130.md>)。

本轮具备任务／距离 OCR、受窗口与预算约束的真实输入、卡住后的多视角观察。新增双 HUD 图标检测在 7 张已知攀爬帧和 7 张非攀爬帧上离线验证 14/14 分离；这不替代不同场景、分辨率或 HUD 状态的实机检验，也不证明成功脱困。当前仍有距离误读、遮挡与姿态误判、环视后路线选择反复、瞬时场景失识。视觉移动回执约为 906–907 ms 连续按住后释放，不能与旧策略的时序混用。交互代码或离线测试不能代替尚未出现的凯亚实机对白证据。

BetterGI 的[新位置探针](<artifacts/kaeya-round5/bgi-position-probe-fixed.json>)已收到匹配的 JS `returned` 回执，返回 `genshin.getPositionFromMap` 平面坐标；它的 `quest_verified:false`，没有独立坐标真值校验，也未验证导航、AutoSkip 或指定选项的真实效果。外部 API 返回与自主视觉进展分别记账。

如需重跑下面的历史对照，在 GUI 手动选 `vision`。CLI 不自动加载模型；先确认本地服务就绪，再运行：

```powershell
.\.venv\Scripts\python.exe -B -m uga windows
# 将窗口标识替换为本次实际 PID:0xHWND：
.\.venv\Scripts\python.exe -B -m uga pilot --target "当次PID:0xHWND" --navigation vision --nav-model bonsai-2-27b --nav-url http://127.0.0.1:6657/v1 --execute --focus-once --steps 180 --seconds 600
```

CLI 不写 `--navigation` 时仍为旧 `compass` 策略，其地形服务默认 `GameScaling-9B-S3`、`http://127.0.0.1:18081/v1`，需按 [9B 启动说明](<scripts/start-gamescaling-9b.ps1>)另行准备。`--focus-once` 只在开始时请求激活一次，失焦后停止。省略 `--execute` 为预览；需要完全不请求模型的只读观察可使用 `--observation-only --steps 1`。游戏须处于中文界面、已追踪凯亚任务且可自由活动，BGI 与 pilot 不得并行控制。传送包装见 [BetterGI 使用说明](<tools/bgi-travel/README.md>)，新原语适配器见[使用说明](<tools/bgi-harness/USAGE.md>)。

交付白名单现纳入 round4／round5 的选定证据、BGI Harness 与 frame-stream 源码及 OCR 脚本；完整回放 HTML 随包提供。归档会遮挡所选游戏截图中的聊天区和 UID 区，并对报告 JSON 副本替换工作区绝对路径及已知进程／窗口标识，工作区原件不改写。最终 ZIP 的重建、隐私扫描、解压运行和哈希核验须以实际生成的 release-manifest 和 verification 文件为准；尚未验证的凯亚剧情仍保持未通过状态。

## 原神：凯亚邀约剧情原型

[执行、证据与限制](<docs/剧情测试.md>) · [五个结局的 BGI 关键词与续跑节点](<docs/kaeya_hangout.md>)。`python -m uga quest` 是新增的专用入口：本地中文 OCR 核对任务、NPC、相册与选项；GameScaling 根据当前画面与攻略提议一个动作。菜单、误选或失焦即停。它不是自动肝完邀约的脚本，不修改模型权重；已实现的技能和实机已验证的效果见实验记录。

## 本地 GameScaling 实验：三维走动与 UI

[运行说明、准备步骤与验收判据](<docs/GameScaling-走动与UI实验.md>)。先在 GameScaling 收录的 GameWorld #18 方块世界里运行：本地视觉模型看帧，给出六段键鼠动作，游戏 API 独立核对水平位移和快捷栏高亮。另有带旧 UI 标定的 Windows 预演入口，不会自动启动游戏、点击账号页面或执行主线。它与下面的 Bonsai／远程路径相互独立。

### 让 Agent 看一眼、执行一步

如果还没有项目虚拟环境，先按下方安装说明配置。用 `python -m uga actions` 查看候选。将例子里的 `1234:0xABCDE` 换成 `windows` 输出的目标标识：

`step` 可用 `--action move_forward` 等预览单步动作；只有显式传入 `--execute` 才向绑定目标窗口发送输入。需要完整闭环的模型控制请用下面的 `agent` 子命令：

```powershell
.\.venv\Scripts\python.exe -B -m uga step --target "1234:0xABCDE" --action move_forward
.\.venv\Scripts\python.exe -B -m uga step --target "1234:0xABCDE" --action move_forward --execute
```

## 通用多协议模型驱动 Agent（源码 CLI）

`uga agent` 每轮向模型发送一张新截图及近期工具回执，模型只提出一个有界动作；UGA 在推理期间松开输入，验证并执行后重新截图。默认是只读预览，不向游戏发键；`--execute` 才启用绑定窗口的实时输入，且游戏失焦或 F8 会停止。它只记录动作与可见观察，`uga_done` 是模型请求停止，不代表目标完成；报告中的 `objective_verified` 不会由模型自行置为成功。

支持 OpenAI-compatible `/v1` 服务，优先使用函数工具调用，不支持时接受严格的单工具 JSON。三种 `--protocol`：`tools`（默认，语义工具）、`gamescaling`（六段 GameScaling 动作块）、`lumine2`（六段 Lumine2 动作块）。三者最终都复用 UGA 截图与输入层；不复制第三方运行时。HTTP 仅允许 loopback/私有网段地址，公网须 HTTPS；不提供 `--api-key-env` 时不发送 Authorization。当前这台机器的已授权验证目标为 `http://127.0.0.1:8090/v1`、模型 `Qwen4-35B-A3B-OBLITERATED`。

```powershell
# 列出该端点模型；替换为 `windows` 输出中的 PID:0xHWND
.\.venv\Scripts\python.exe -B -m uga windows
.\.venv\Scripts\python.exe -B -m uga models --base-url http://127.0.0.1:8090/v1
# 默认 preview：只调用模型、保存报告，不发游戏输入
.\.venv\Scripts\python.exe -B -m uga agent --target "1234:0xABCDE" --base-url http://127.0.0.1:8090/v1 --model Qwen4-35B-A3B-OBLITERATED --protocol tools --goal "前往奥摩斯港的指定传送锚点" --steps 20 --seconds 300
# 实时控制必须明确加 --execute；3 秒准备期内可切换目标窗口或按 F8 取消
.\.venv\Scripts\python.exe -B -m uga agent --target "1234:0xABCDE" --base-url http://127.0.0.1:8090/v1 --model Qwen4-35B-A3B-OBLITERATED --protocol tools --goal "前往奥摩斯港的指定传送锚点" --steps 20 --seconds 300 --execute --delay 3
```

工具动作包括观察、W/A/S/D 行走、相机转动、单次 F 交互、短宏、传送请求和停止请求。行走档位为 `tap=60 ms`、`short=200 ms`、`medium=500 ms`、`long=1000 ms`、`extended=2000 ms`。宏最多 8 步、每次累计时间不超过 5 秒；鼠标增量、滚轮、等待与按键均受白名单和上限约束。地图只能依当前截图操作：地图关闭时才单击 M；地图已开时不得再次切换，拖动/选择/确认均须以可见画面为依据，并在传送后等待、重新观察。截图上的地图标记、API 返回或加载画面都不是到达证明。

直接 BetterGI 路点传送是可选项：先用 `python -m uga bgi --root F:\BetterGI install` 安装独立适配器（只写入独立 JS 包/脚本组，不触发任务），再加 `--bettergi-teleport --bettergi-root F:\BetterGI --tp-json F:\BetterGI\GameTask\AutoTrackPath\Assets\tp.json`。只会在目标按名称唯一匹配时使用 `tp.json` 坐标；通用名称或歧义拒绝直接传送，应退回可见地图 UI。BetterGI 原生传送调用不可由此适配器中断；超时/启动结果不明时代理会停止且不重试，回执始终标记 `arrival_verified:false`，仍需新截图确认落点。该闭环当前仅为源码 CLI 功能，不代表已合并进旧便携版，也不把本地模型响应当作导航验收。
