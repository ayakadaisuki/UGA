# 本地剧情 Harness 验收记录

记录日期：2026-11-30（Asia/Shanghai）。本页保留下列已保存报告所对应构建的 Lantern Post 桌面验收数字，运行入口按当前源码说明。Lantern Post 已有完整桌面闭环成功记录；原神凯亚邀约未通过，新增视觉 run 与离线提案见[逐次视觉实测记录](<凯亚视觉导航实测-20261130.md>)。历史便携复验不能代替当前全部新增功能的重建验收。

## 1. 验收对象与能力边界

当前已完成桌面闭环验证的是 **Lantern Post／雾港来信**：本项目自有、独立进程中的 Win32 小游戏，采用第一人称光线投射画面、可见小地图和离散格点移动。它不是原神窗口、原神剧情复刻或官方演示模型的测试替身。小游戏可以接收真实键鼠，由自己的事件处理器决定移动、墙体碰撞、交互、分支和结局。

代理通过 Win32 `PrintWindow` 获取新建游戏窗口的 960×540 客户区 RGB 截图。策略从可见小地图读取地面、墙、角色朝向和当前目标，每次截图后重新 BFS；在对白画面识别并记住灯印颜色，在顺序会变化的回答行中匹配先前灯印。它使用共享的专用 HUD 几何／颜色规范，没有从游戏引擎取得位置、地图状态、种子、答案或事件 witness，也没有加载 GameScaling 权重。对白记忆是可见灯印的跨帧记忆，不是通用自然语言推理；导航依赖这个自有小游戏的完整小地图，不是从任意三维场景恢复地形。

[官方演示](https://mihoyo-gamer.github.io/)仅是项目目标参考。本页结果不能推出与该演示模型同等的能力、速度或任意商业游戏剧情自治能力。

## 2. 实现与证据的分离

| 组件 | 职责 |
|---|---|
| [游戏逻辑](<../uga/lantern_game.py>) | 创建地图、NPC 位置、灯印与选项顺序；处理碰撞、交互、回答正确性；生成事件 witness。 |
| [独立 Win32 宿主](<../uga/lantern_window.py>) | 独立进程中的真实窗口；`WM_PAINT` 与 `WM_PRINTCLIENT` 绘制相同缓存画面；响应扫描码与点击。 |
| [公共 HUD 规范](<../uga/lantern_hud.py>) | 固定几何、颜色和可见标记。它是专用视觉接口约定，不含当前地图或答案状态。 |
| [截图策略](<../uga/lantern_policy.py>) | 只接收截图，解析小地图、重建 BFS 路线、读取并记住对白灯印、匹配回答。 |
| [桌面运行器](<../uga/lantern_runner.py>) | 创建游戏进程，绑定唯一标题和 PID/HWND；隔离截图工作进程；检查前台与停止条件；下发真实输入；循环结束后核对 witness。 |
| [输入驱动](<../uga/native.py>) | 使用 Windows 前台扫描码键盘和鼠标输入，并提供松键清理；Lantern 运行器限制为 W、A、D、F、Space 和画面中回答行点击。 |
| [GUI](<../uga/harness.py>) |「原神 · 凯亚任务」提供视觉实验与只读预览；「本地练习与回归」分别提供独立桌面游戏与不发键离线回归。显示观察画面、步骤及停止状态。 |

三个导航阶段依次是找到引航员、带灯印找到守望人、到灯台点亮航灯。W 前进一步，A／D 转向，F 交互，空格推进对白；回答由真实鼠标点击命中可见选项行。桌面运行没有将策略决策直接调用为游戏内部动作。

## 3. 成功判据：结局画面加全五事件

视觉循环只把截图交给策略。结束后，运行器才读取游戏进程生成的 `game-verdict.json`。`source` 为 `independent_game_event_handlers`，表示由独立于代理策略的游戏事件处理器记账；它与代理仍属同一项目，不是第三方或抗篡改认证。

运行器的 `verified()` 要求同时满足：

1. 策略从截图检测到结局卡，停止原因为 `ending_card_visible`。
2. 游戏 witness 的 `success` 为 `true`。
3. witness 的事件列表完整且严格按以下顺序出现：

   | 事件 | 游戏内含义 |
   |---|---|
   | `pilot_met` | 在引航员地点成功交互。 |
   | `seal_received` | 完成引航员对白并接到灯印。 |
   | `keeper_met` | 在守望人地点成功交互。 |
   | `seal_matched` | 所选回答与本局灯印匹配。 |
   | `beacon_lit` | 在灯台地点成功交互并进入结局。 |

4. 代理此前从对白截图记住的灯印非空，并与 witness 的 `signal` 一致。
5. 运行器记录的各类输入计数与游戏收到的各类输入计数完全一致。

只看到变化的画面、发送了按键、走到了某个点或检测到结局色条，都不足以单独计成功。若结局图像与游戏证据不符，会标记 `game_evidence_mismatch`。较早列出的四次成功运行，游戏 witness 另记录 `collisions: 0`；零碰撞是这些报告的观测事实，不是 `verified()` 的额外条件。最终重建后的两次复验另列于下表。

## 4. 本地运行方法

### 源码 GUI

需要 Windows、带 Tk 的 Python 3.11，以及 [Windows 依赖清单](<../requirements-windows.txt>)中的 Pillow、PyDirectInput 和 psutil。在项目根目录执行；已有虚拟环境不必重建：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -B -m uga harness --seed 7 --output-dir artifacts
```

在「本地练习与回归」保留种子 `7`，点击「启动练习并自动过剧情」。会另开标题以「雾港来信 · UGA」开头的游戏窗口并在启动时尝试激活一次。随后保持游戏在前台，停止手动键鼠操作；代理会自动寻路、交谈、记忆和选答。结束后游戏窗口关闭，面板保留最终状态，可点「打开本次结果」。

「离线像素回归（不发键）」是较早的进程内合成关卡，会直接模拟环境动作，用于规则回归；它不是本页的独立 Win32 桌面输入验收。

### 源码 CLI

```powershell
.\.venv\Scripts\python.exe -B -m uga lantern --seed 7 --output-dir artifacts --execute
```

参数以 [CLI 实现](<../uga/__main__.py>)为准：

| 命令 | 参数 | 默认／要求 |
|---|---|---|
| `harness` | `--seed` | 整数，默认 `7`；设置 GUI 初始地图种子。 |
| `harness` | `--output-dir` | 默认 `artifacts`。 |
| `lantern` | `--seed` | 整数，默认 `7`。 |
| `lantern` | `--output-dir` | 默认 `artifacts`。 |
| `lantern` | `--execute` | 必须显式提供，否则报参数错误；只允许向本次新建游戏发输入。 |

`lantern` 当前没有 `--target`、`--seconds` 或 `--max-steps` 参数。它自己创建并绑定游戏；内部 `run()` 默认预算为 120 秒、280 次观察。CLI 打印 JSON 报告，证据验证成功退出 `0`，未成功退出 `1`。

### 便携版

已构建入口为 [UGA-Harness.exe](<../dist/UGA-Harness/UGA-Harness.exe>)。分发、复制或从归档解压时，必须保留**整个 `UGA-Harness` 文件夹**及 `_internal` 等全部内容，放到可写目录后运行；不能只取 EXE，也不要直接在压缩包内运行。便携版包含 Python／Tk 等运行时，无需另装 Python。

直接双击 EXE 无参数启动 GUI，默认结果写入 `%LOCALAPPDATA%\UGA-Harness\runs`。以下命令从项目根目录运行，可显式指定结果目录：

```powershell
.\dist\UGA-Harness\UGA-Harness.exe harness --seed 7 --output-dir artifacts
.\dist\UGA-Harness\UGA-Harness.exe lantern --seed 42 --output-dir artifacts --execute
```

项目根目录的 [UGA-Harness.cmd](<../UGA-Harness.cmd>)优先调用便携版并把结果写到项目 `artifacts`；若未找到便携版，才使用项目 `.venv`。便携版无参数输出路径与项目启动脚本的输出路径不同，由 [便携入口](<../scripts/portable_harness.py>)和启动脚本分别决定。

## 5. 停止与输入边界

- 按住 **F8** 是实现中的停止入口；它以系统键态轮询，短触可能漏过。小游戏窗口也处理 F8／Esc 关闭。
- 切离或最小化目标游戏会停止；只在启动时激活一次，失焦后不会重新抢回。GUI「停止」设置取消事件；点击面板本身也可能先触发失焦停止，以实际报告为准。
- 关闭游戏、达到时间／观察预算、截图超时、未知画面、灯印或选项不完整、动作后持续没有可见响应，都会结束本次运行或拒绝后续输入。
- 运行器拒绝在用户按住修饰键、左键或待发送游戏键时继续发对应输入。每个键为短按后释放；`finally` 尝试释放代理持有的键并关闭子进程。
- 不要并发运行多条桌面执行命令，也不要在运行中手动按移动键。窗口检查和 Windows 输入投递不是原子操作；进程被强杀、系统卡死等情况不在松键保证范围内。

已保存的 [安全停止汇总](<../artifacts/desktop-safety/summary.json>)验证了两个具体场景：

| 测试 | 停止原因 | 输入次数 | 松键确认 | 计为成功 |
|---|---|---:|---|---|
| 三次输入后取消 | `cancelled` | 3 | `true` | `false` |
| 三次输入后最小化目标 | `target_inactive` | 3 | `true` | `false` |

这些报告证明所列取消／失焦路径，不把未单独保存证据的 F8 操作宣称为本次实测结果。

## 6. 已保存桌面成绩与证据

以下数据逐项读取自报告。观察数是 `steps`，输入数是 `inputs` 各类别总和，用时为 `elapsed_s`，不代表固定推理频率或官方演示帧率。

| 运行方式 | 种子 | 观察数 | 输入数 | 用时 | 灯印 | 报告与游戏 witness |
|---|---:|---:|---:|---:|---|---|
| 源码桌面 | 7 | 101 | 100 | 13.25 秒 | `tide` | [report](<../artifacts/desktop-validation/lantern-avb5u12a/report.json>) · [witness](<../artifacts/desktop-validation/lantern-avb5u12a/game-verdict.json>) |
| 源码桌面 | 8 | 116 | 115 | 15.31 秒 | `tide` | [report](<../artifacts/desktop-validation/lantern-_g92or3m/report.json>) · [witness](<../artifacts/desktop-validation/lantern-_g92or3m/game-verdict.json>) |
| 便携 CLI | 42 | 105 | 104 | 13.80 秒 | `ember` | [report](<../artifacts/portable-validation/lantern-5sw0x7qt/report.json>) · [witness](<../artifacts/portable-validation/lantern-5sw0x7qt/game-verdict.json>) |
| 便携 GUI 按钮（较早构建） | 7 | 101 | 100 | 13.36 秒 | `tide` | [report 副本](<../artifacts/portable-gui-validation/report.json>) · [witness](<../artifacts/portable-gui-validation/game-verdict.json>) |
| 最终重建便携 CLI | 42 | 105 | 104 | 13.39 秒 | `ember` | [report](<../artifacts/final-portable-validation/lantern-s7cyysz6/report.json>) · [witness](<../artifacts/final-portable-validation/lantern-s7cyysz6/game-verdict.json>) |
| 最终重建便携 GUI 按钮 | 7 | 101 | 100 | 12.91 秒 | `tide` | [report](<../artifacts/final-portable-gui/lantern-c28b_ncv/report.json>) · [witness](<../artifacts/final-portable-gui/lantern-c28b_ncv/game-verdict.json>) |

六次均记录 `mode: owned_desktop_game`、`commercial_game: false`、`success: true`、`stop_reason: ending_card_visible`，并核对完整五事件。种子 8 的正确灯印在第二行，便携种子 42 的正确 `ember` 也在第二行；这与固定点选第一行不同，但仍是本小游戏的专用视觉规则。

便携 GUI 的[回放](<../artifacts/portable-gui-validation/replay.gif>)、[最后画面](<../artifacts/portable-gui-validation/final.png>)和[逐步轨迹](<../artifacts/portable-gui-validation/trace.jsonl>)与报告一并保留。该报告是原始 AppData 运行目录的副本，内部 `report_path` 仍指向原始 `lantern-bpchkxxf`，没有为了移动副本而改写；阅读副本时以同目录证据为准。

成功表不是目录中所有尝试的成功率。以下失败记录同样保留，不计通关：

| 报告 | 结果 |
|---|---|
| [早期种子 7 捕获尝试](<../artifacts/desktop-validation/lantern-k3o9on8b/report.json>) | `map_or_heading_unreadable`，1 次观察，0 输入，`success: false`。 |
| [早期种子 7 输入尝试](<../artifacts/desktop-validation/lantern-avn_o8o2/report.json>) | `no_visible_response`，记录一次 A，`success: false`。 |
| [源码种子 42 失焦尝试](<../artifacts/desktop-validation/lantern-fr364jw3/report.json>) | 第 14 次观察时 `target_inactive`，14 次输入，`success: false`；独立的便携版种子 42 成功报告另列于上表。 |

上述成功运行的 `lantern-*` 目录包含 `report.json`、`game-verdict.json`、`trace.jsonl`、语义节点 PNG、`final.png` 和 `replay.gif`。异常运行只能保存当时已取得的证据。GIF 是采样回放，不是逐帧原始录像；最终判定应同时看报告、轨迹和游戏 witness。

## 7. 回归测试

[2026-11-30 最终回归日志](<../artifacts/regression-final-20261130.log>)的末尾为：

```text
Ran 221 tests in 21.760s
OK (skipped=1)
```

即 **220 passed + 1 skipped（221 total）**。跳过的是需主动启用的已保存真实截图 OCR 测试；这是测试用例数量，不是游戏通关次数。普通单元测试拦截输入，不会操作桌面；桌面成功与停止测试以本页独立报告为证。

[Lantern 测试](<../tests/test_lantern.py>)覆盖种子 `0, 1, 2, 3, 7, 8, 13, 21, 42, 99` 的像素策略完成、三种灯印与变化的选项顺序、零碰撞、缺少对白记忆时拒选、错误回答失败、黑白／错误尺寸画面拒绝输入、证据不匹配拒绝成功，以及游戏自身的碰撞／交互判定。该十种子测试在进程内调用游戏与策略，是回归测试，不替代真实桌面证据。

可重新执行普通回归：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## 8. 原神凯亚：实测未通过，保留局部接近与失败证据

完整过程见[凯亚实测报告](<凯亚实测报告-20261130.md>)。BetterGI 一次传送后，截图目标距离为 165 m；主代理辅助调整到 124 m。这段准备与之后的手动辅助绕树，不计自主寻路成绩。

| 实机运行 | 发送输入 | 距离证据 | 实际结果 |
|---|---:|---|---|
| [旧版方向与地形门控](<../artifacts/kaeya-live-20261130/autopilot/pilot-ctb43dyl/report.json>) | 1 次转向 | 124 m | `forward_footing_unconfirmed`，无前进。 |
| [较明确姿态策略，金色距离修复前](<../artifacts/kaeya-live-20261130/autopilot/pilot-4l811hf_/report.json>) | 4 | 124 m 起步，最终报告距离为 null；末图可见 118 m | `marker_distance_unavailable`，暴露原始 OCR 的 8／118 m 冲突。 |
| [距离修复后的自主接近](<../artifacts/kaeya-live-20261130/autopilot/pilot-h5thrbrl/report.json>) | 5 次 W 长按 | 118→117→116 m | 树根附近停滞，`no_distance_progress`。 |
| [最终姿态提示 v2](<../artifacts/kaeya-live-20261130/autopilot/pilot-gyo4o5hx/report.json>) | 0 | 117 m | 模型将站立误判成滑翔；三次观察后以 `forward_footing_unconfirmed` 停止。 |

以上是早期 compass／9B 策略的独立记录，均未记录 NPC 接触、对白推进、剧情转场或结局，`confirmed_ending:false`。当时的输入时序为请求约990 ms的连续W长按（实机回执约1000 ms），可见侧绕行上限600 ms；F／Space为约33 ms点按后释放。凯亚实机没有触发F／Space，这两类点按的验证来自单元测试。后续 `vision` run 的移动回执约906–907 ms，不能把两阶段时序和成绩混为一谈。

本轮还修复全屏对称黑边引起的 HUD 比例、遮挡处理与金色任务距离 OCR；姿态提示要求选择最可能状态，低体力不再否决普通走路。但目前缺少可用的局部避障路线，模型也无法稳定区分树旁站立与滑翔／攀爬，不能将其包装为已解决的通用自动寻路。

当前源码 GUI 的「原神 · 凯亚任务」默认 `vision`，连接 `bonsai-2-27b` 与本机 `http://127.0.0.1:6657/v1`；默认600秒，可选至1800秒，最多180次观察，并非旧版120秒限制。只读预览不发键。旧 `compass` 模式才使用18081的9B地形服务；外部模型、服务端与BetterGI不在便携包内。复现方法见 [README](<../README.md>)。

round4 四次视觉运行输入数为25／29／28／35，`visual-third` 有117→末次101 m（曾98 m）、`visual-survey` 有101→95 m的局部进展；round5 `vision-two` 为7条输入、94→89 m后unknown。其余运行、距离异常、失焦前台记录与零输入离线攀爬提案见[逐次视觉实测表](<凯亚视觉导航实测-20261130.md>)。截至该表的九次视觉run全部 `reached_npc:false`、`transitions:[]`、`confirmed_ending:false`，不称凯亚通过。
