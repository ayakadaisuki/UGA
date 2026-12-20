# 原生 Lumine2 / SASH 与 BetterGI 本地资产审计

审计日期：2026-12-13（Asia/Shanghai）<br>
范围：仅核对指定目录 `F:\UGA`、`F:\AI`、`F:\BetterGI`、`F:\Universal Game Agent` 中与 Lumine2/SASH、模型文件、服务接口、BetterGI 包装和可复用导航能力有关的文件。未扫描整盘。**本次只读：未操作游戏、未启动/停止/探测服务、未读取密钥、未更改外部资产；唯一预期写入是本审计文档。**

## 结论摘要

1. **原生代码在 `F:\Universal Game Agent\third_party\Lumine2`，而不是当前 `F:\UGA` 工作区。**前者包含 Lumine2 Windows client 与 Linux/WSL SASH server 源码，仓库 HEAD 为 `cebe9b4d904ee9d145221cc91bb449529de4465f`；该检出有一组 UGA 本地改动，不能当成未经修改的原版。`F:\UGA` 中没有 `third_party/Lumine2`、`models` 或 `tools/bgi-harness` 目录，因此它可通过自己的 HTTP/wire adapter 接入 SASH，但不能据当前路径直接依赖 sibling checkout 的 client venv 或 BGI source package。
2. **资产不等于可部署原生栈。**可见两套文件名标为 Lumine2 的 GGUF Q4 权重/投影器（各约 5.83 GB + 0.62/0.92 GB）；本次允许目录未找到对应的原始 Transformers checkpoint 或这两套 GGUF 的来源、模型卡/许可副本与转换记录。Lumine2 上游 README 声明“原始模型权重”采用 Apache-2.0，但本地没有证据确认这两套文件确为对应上游权重的转换、是否携带必要声明或能否再分发。原生 SASH 文档描述的是基于 Transformers/CUDA 的服务，不能仅凭 GGUF 文件名推定它可直接加载这些 GGUF。
3. **服务现状只引用既有记录，不作实时探测。**`F:\UGA\docs\handoff\UGA-无人值守视频跟跑交接-20261213.md` 记载 `127.0.0.1:18101/health` 曾返回 `status=ok, engine=sash, busy=false`。本次遵守限制，没有复查当前端口/健康状态。该服务的二进制、模型来源路径及运行环境不由这个 Windows checkout 的存在所证明。
4. **大模型指挥 + 本地小模型短程执行已有清晰分层。**`scripts/director_newapi_lumine2.py` 默认把 `tools` 协议的大模型路由（`127.0.0.1:3425/v1`）和 `lumine2_movement` 路由（`127.0.0.1:18101/v1`）分开；`uga.model_adapter` 明确指出协议名表示 wire 格式，不证明服务器真是 Lumine2。保留这一边界优于将两个模型混成一个“万能 API”。
5. BetterGI 是独立安装的外部程序。检查到 `F:\BetterGI\BetterGI.exe` 产品版本 `0.67.0`，以及安装在 `User\JsScript` 下的 `UgaHarness`、`UgaTravel`、`UgaStream` 包装目录。包装可复用部分位置/传送/路线/对白 API，但回执或坐标返回不等于到达、任务完成或对白生效。

## 资产、版本与证据

| 项目 | 已见事实 | 证据与限制 |
|---|---|---|
| 目标工作区 | `F:\UGA` 当前 git HEAD 短号 `580d310`，工作区原本有多项未提交修改/新增文件。本轮未处理它们；`docs/audits` 原先不存在。该树内 `configs/` 有 Qwen4/Basalt 配置；`scripts/director_newapi_lumine2.py` 是两路编排入口。 | `git status --short`（只读）；`configs/qwen4-follow-local.json`；`configs/basalt-qwen4-local.json`；`scripts/director_newapi_lumine2.py`。本次不要用清理/还原来“整理”工作区。 |
| Lumine2 上游检出 | `F:\Universal Game Agent\third_party\Lumine2` 的 HEAD 是 `cebe9b4d904ee9d145221cc91bb449529de4465f`。`client/pyproject.toml` 与 `server/pyproject.toml` 各写 package version `0.1.0`；这不是模型权重版本。检出中 client 有 tracked 修改及 untracked UGA 文件：`gamescaling.py`、`input_policy.py`、workspace window capture、UGA Genshin prompt 与测试等。服务端在所见状态下无同类工作区改动。third_party 索引明确说这个 vendored 源码目录没有包含/下载 Lumine 权重与 SASH 运行时；`models/` 下的 GGUF 是另见的独立资产。 | `F:\Universal Game Agent\third_party\README.md`；`third_party/Lumine2/README.md`；两份 `pyproject.toml`；`git status --short`。请保留这些本地改动并与 upstream 分开管理。 |
| 原生代码/权重许可声明 | Lumine2 根目录、client、server 均随有 Apache-2.0 `LICENSE`；上游 README 进一步声明原创代码、文档和模型权重均 Apache-2.0。它只支持“上游原创材料”的声明，不能单独证明本机 GGUF 文件来源/完整性、转换链与许可通知，也不自动覆盖依赖、BetterGI 或游戏资产。 | `F:\Universal Game Agent\third_party\Lumine2\LICENSE`、`client/LICENSE`、`server/LICENSE`、`client/README.md`、`third_party/Lumine2/README.md` 第 289–293 行。 |
| 本机 GGUF | `models/Lumine2-GGUF-Q4/Lumine2.Q4_K_M.gguf` 5,831,993,696 B，配 `Lumine2.mmproj-Q8_0.gguf` 624,229,952 B；`models/Lumine2-GGUF-AtomicQ4/Lumine2-Q4_K_M.gguf` 5,831,992,480 B，配 `mmproj-Lumine2.gguf` 921,704,384 B。文件日期为 2026-12-04。 | `F:\Universal Game Agent\models\Lumine2-GGUF-Q4\`、`...\Lumine2-GGUF-AtomicQ4\`。本次只检查路径、文件名、长度和时间，未读取权重、未计算哈希、未找到相邻许可/模型卡；来源、量化工具、投影器配对和再分发权均待核。 |
| SASH 服务端部署需求 | SASH server 源码存在；`server/.venv` 在该检出下不存在。server 项目要求 Python `>=3.13`，锁定一组 PyTorch/Transformers/CUDA 依赖；README 推荐 Linux/WSL2、CUDA 13.0/13.3 与 RTX 5090/H100，并说原生 Windows server 未验证。 | `F:\Universal Game Agent\third_party\Lumine2\server\pyproject.toml`、`server/README.md`、`server/docs/INSTALL.md`。仅表示此 checkout 中未看到 server venv，不排除其他 WSL/主机上部署。 |
| BetterGI | Windows 文件版本 `FileVersion 0.67.0.0 / ProductVersion 0.67.0`。已安装 `User/JsScript/UgaHarness`（manifest `0.1.0`）、`UgaTravel`（manifest `0.1.0`）和 UgaStream。安装版 Harness `main.js` 的 operation switch 没有 `teleport_point`；UgaTravel 则是固定单目的地的 `genshin.tp` 包装。 | `F:\BetterGI\BetterGI.exe` 文件属性；`F:\BetterGI\User\JsScript\UgaHarness\manifest.json`、`main.js`；`User\JsScript\UgaTravel\manifest.json`、`main.js`。sibling 源码 `F:\Universal Game Agent\tools\bgi-harness\manifest.json` 为 `0.2.0` 且含 teleport；该源码版本与当前安装的 Harness `0.1.0` 不一致，不能假设功能已部署。 |
| BetterGI 服务/许可证 | 本地是独立安装的 BetterGI 程序，不是 UGA/Lumine2 子模块。许可记录说明未找到能确认整个 BetterGI 应用许可的根级文本，故不作再分发授权判断。 | `F:\UGA\docs\第三方来源与许可.md` 第 7–9 行；`F:\Universal Game Agent\tools\bgi-harness\USAGE.md`。 |

## 原生 Lumine2、SASH 与 UGA 接口差异

### 原生面

- Windows client 负责抓取游戏窗口、编码当前帧、发 HTTP 请求、解析 action block、执行键鼠并响应 Ctrl+F12/Ctrl+C 停止；它连接已运行的 server，本身不管理 server 生命周期。原生 README 的示例 endpoint 是 `http://localhost:8000/v1/chat/completions`。
- 原生动作协议按每 200 ms 观察一次并返回六个约 33 ms 的键盘时隙，加一份相机相对位移；模型 action grammar 可包含多种键/鼠标动作。**原生 client/模型可按画面猜测地图操作，但没有 UGA 意义上的命名传送、确定性任务路线定位器或任务徽标 API。**
- SASH 是原生推理/会话服务器：OpenAI-style `POST /v1/chat/completions`、`GET /health`、`POST /reset`。它维护 server 侧共享 history/KV，一个请求运行中并发请求返回 409；它不是普通“任意兼容 JSON”的文本模型服务。`/reset` 对会话上下文很重要。
- 上游 README 还警告 server 默认无认证、启动脚本默认监听 `0.0.0.0`；这是上游默认行为说明，不是本次对当前监听地址的探测。单机部署应明确绑定 loopback 或用防火墙隔离，避免把未认证服务暴露到不可信网络。
- 本机已知 `18101` 是本项目对接 SASH 的端口；上游文档默认值为 8000。端口差异属于本地部署路由，不代表原生协议改变。

证据：`F:\Universal Game Agent\third_party\Lumine2\client\README.md`、`client/lumine2_client/model/client.py`、`client/lumine2_client/model/action_protocol.py`、`server/docs/API.md`、`server/docs/ARCHITECTURE.md`。

### SASH 本身的边界

SASH（Sliding-And-Sawtooth Hybrid）就是此检出里原生 Lumine2 server 的推理与上下文管理实现，源代码位于 `server/sash/`，并非额外的 Windows 小模型或 BGI 插件。`server/docs/ARCHITECTURE.md` 描述两种 server 侧历史：recent history 默认保留最多 120 帧（5 Hz 下约 24 秒）的连续观察/动作；episodic history 默认保留最多 15 个推理 episode（观察、推理、动作）。生成推理时将该步提升为 episode 并清除 recent history，超过上限时滑动移除旧内容；action-only 模式只保留滚动 recent history。这些是上游文档和源码设计，未在本轮做性能或长时间运行验证。

因此，UGA 中的大模型任务状态、视频攻略、任务徽标、BGI 坐标/路线回执和独立成功验收仍属于 UGA 上层；它们不会因为连接 SASH 自动成为其上下文。跨 session 或改变目标时，需明确如何重置 SASH、如何提交新 system prompt，以及哪些摘要由 UGA 自己保存。API 文档还说明每次只取当前 system prompt 和当前一帧，传入更早的 messages 会被忽略；不要用追加大量聊天历史代替 SASH 的状态契约。

### UGA 对原生栈的扩展面

- UGA 自己的 `OpenAICompatibleAdapter` 能选择 `tools`、`gamescaling` 或 `lumine2` wire parser；代码注释明确“wire protocol ≠ serving model identity”。因此 `--movement-protocol lumine2_movement` 只说明 UGA 将响应按 Lumine2 动作语法解析，不可单独当作原生 Lumine2 server / 权重鉴定。
- `director_newapi_lumine2.py` 将高层大模型工具调用与 Lumine2 movement worker 分开；worker 接收短目标、使用新鲜截图、按 UGA Executor 与租约检查执行并回传结果。代码会在 Lumine2 路由首次请求前 `POST /reset`，避免不同 UGA session 继承同一 SASH server 的旧 history/KV；复位未确认则 fail closed。不要将 NewAPI 的普通工具 JSON 直接当 Lumine2 action block。
- sibling checkout 的 `client/model/gamescaling.py` 是额外 client backend：强制 `127.0.0.1`、支持 GameScaling 输出 block、过滤为受限移动键/相机动作；这是 UGA patch，不是原生 SASH server 能力。它不能证明 `F:\UGA` 本身包含该客户端代码。
- `configs/basalt-qwen4-local.json` 描述另一个 loopback OpenAI-compatible Basalt/Qwen4 profile（8090），模型别名 `Qwen4-35B-A3B-Parasyte`、权重路径在 `D:/models/...`。它与 18101 SASH 在格式、服务端状态、权重及会话管理上不同，不能互相冒充。配置中没有读取或访问凭据。

## 可复用能力清单（均属 UGA/BGI 侧，不应标作 Lumine2 原生功能）

| 能力 | 可复用实现与用途 | 边界/验收条件 |
|---|---|---|
| 大地图传送 | `F:\UGA\uga\teleport_tool.py` 从截图检测地图打开状态、任务黄圈、玩家箭头、白色传送点/神像与传送按钮；可以经 UGA 本地 profile 选择路点。BetterGI 的独立 `UgaTravel` 包装会调用 `genshin.tp(x,y,true)`，但当前安装脚本仅固定传送一个登记目的地；sibling 源码 Harness 0.2.0 才记录了有命名路点检查的 `teleport_point` operation。 | UI 传送要识别地图/选点/按钮并在加载后重采帧；BGI 直接传送须唯一匹配已登记命名路点。当前安装 Harness 0.1.0 不包含文档中 0.2.0 的 teleport operation；不可把 sibling 源码功能误作安装版能力。任何点击/API 返回/等待结束都不是到达证明；确认到达仍需新鲜世界 HUD/地标。不要让远程 API 提供任意原始代码或自由坐标。 |
| 小地图匹配/路线定位 | `F:\UGA\uga\guide_tracker.py` 提取 72×72 环形小地图的地形/边缘、亮度分层、色彩、箭头航向和黄色任务圈特征，并与攻略/视频轨迹参考帧匹配；`guide_trajectory.py` 保存路径轨迹/方向。 | 是 UGA 定制的屏幕视觉局部化，不是上游 Lumine2 能力；相机旋转、层级、视角/缩放变化可产生歧义。报告必须保留匹配分数、当前帧、新鲜度和独立位移证据，不能把小地图方向直接等同现实前进方向。 |
| 任务徽标/屏外箭头 | `F:\UGA\uga\observation.py` 的 `inspect_quest_marker`、`marker_direction`、`quest_marker_hint` 从当前帧输出模板分数、箭头向量、屏幕侧向及距离标签；可同时与小地图轨迹给大模型/小模型提示。 | `docs/handoff/UGA-无人值守视频跟跑交接-20261213.md` 已记录实帧可能返回 `quest_marker=null`，方向受镜头/蓝光影响，单靠提示小模型仍可能只转镜不移动。屏外箭头只给搜索方向，必须结合可走地形；缺徽标就丢弃旧方向。此能力是 UGA 自有 CV 扩展，不是 Lumine2/SASH 内置 API。 |
| BetterGI 位置/路线/对白 | 安装版 `UgaHarness 0.1.0` 的 `main.js` 可调用 `genshin.getPositionFromMap()`、`getCameraOrientation()`、`pathingScript.run/runFile`、AutoSkip 与指定对白关键词 API；独立 `UgaTravel 0.1.0` 才调用 `genshin.tp`。 | `F:\BetterGI\User\JsScript\UgaHarness\main.js` 与 `UgaTravel\main.js` 已按路径区分。`docs/第三方来源与许可.md` 记载位置 API 曾有匹配 JS `returned` 回执，但只确认调用返回，坐标真值、路线、AutoSkip/对白效果均未由该回执证明。路线/对白原生方法有不可抢占区间；预算超时不等于已停止。每种原语都要独立授权、回执与画面复核。 |

## 授权与移植边界

- **代码**：Lumine2 原生 Client/SASH source 有 Apache-2.0 文本；保留 license、NOTICE/第三方归属，并给本地改动加清晰 patch/change notice。UGA 源码整体无统一根级许可证的证据，不能因为同目录有 Apache-2.0 就把 UGA 或 BetterGI wrapper 一概标成 Apache。
- **模型**：上游 README 声明其原创权重 Apache-2.0；但两套具体 GGUF 与投影器目前只有文件级证据，没有本地证据能证明其 checkpoint 来源、量化版本、对应上游权重和必要许可通知、可再分发权或兼容原生 SASH。模型权重与软件 source license 必须分别确认；在确认前只可作为本地已见资产，不应打包/发布或断言这两套就是已核许可的原生权重转换。
- **运行时**：SASH 要求的 Linux/CUDA/Transformers 环境与 Windows Client venv 分离。相邻 checkout 中有 Windows client venv，但未见 server venv；不要把当前 `18101` 历史健康回执扩展成“模型路径、server 安装或当前端口已审计”。
- **BetterGI/游戏**：BetterGI 是外部产品，UGA wrapper 调用其 API，不含其二进制或内部实现；没有本地整体许可凭据。用户须依自己取得的软件版本与条款使用，不应把 BetterGI、游戏文件、路线库或模型嵌入 UGA 发布物。

## 对 F:\UGA 重开发的建议

1. 将 `F:\Universal Game Agent\third_party\Lumine2` 视作“上游来源检出 + 本地 patch”而非 `F:\UGA` 已有依赖。若要迁移，先固定 `cebe9b4...`、保存现有 client patches/未跟踪文件清单和许可证，再由单独 commit/patch 移入目标；不要覆盖、清理或直接把整份工作树称为原版。
2. 先明确运行目标：若选择原生 SASH，就要从可核许可的 Lumine2 checkpoint、支持的 Transformers/SASH 环境和模型来源记录重新核对部署；GGUF 方案应明确是 llama.cpp/自建服务路径，并独立做 SASH/GGUF 兼容性判定，不能只改 URL 伪装为 SASH。
3. 保留“两层控制”：API 大模型作为高层 planner/tool caller，负责任务阶段、例外和大范围判断；本地 Lumine2 只执行一段短期 movement/camera 目标并返回新鲜观测。仍由 UGA 强制输入白名单、动作/时间预算、单一 controller lease、复位确认、失败松键和到达独立验证；若当前阶段只准走路，应在执行器中强制 WASD/有界镜头，不能依赖提示词自律。
4. 将命名传送、地图/小地图定位、任务徽标检测、BGI 原语留在 UGA adapter/tool 层。大模型可以调用经过登记的工具，但不应传入任意 JS、原始 BGI 路线、任意坐标或密钥；每次传送和交互仍由本地策略与新鲜截图决定。
5. 做部署清单：repo commit + patch hash、实际模型文件和投影器 hash/出处/许可、服务进程/端口与 checkpoint 来源、client/server 版本、协议类型及 session-reset 责任方。现有 UGA handoff 对徽标的实机反例表明，应把 `quest_marker=null` 和错误方向作为一等状态，不把参考视频方向写死为导航命令。

## 本次核验限制

没有执行服务 health、进程/端口检查、API 请求、模型加载、许可证网站查询或权重解析；服务健康只引用 2026-12-13 既有交接记录。文件尺寸与 git 状态是本次读取时的本地快照；本次未计算模型 SHA256。`F:\AI` 路径模式检索未见 Lumine2 文件，但这不代表未列出的系统目录/WSL/外接主机不存在模型或服务。
