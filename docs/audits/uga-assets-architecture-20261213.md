# UGA → 原生 Lumine2 迁移审计（2026-12-13）

## 结论摘要

现有树已包含一个可工作的 **MCP stdio 外壳 + UGA 主机观测/输入 + Lumine2 动作格式适配器**，足以作为最小重建的安全与数据基础；但不能据此称为“原生 Lumine2 客户端集成”。[`uga/model_adapter.py`](../../uga/model_adapter.py#L1-L10) 明确说明 `lumine2` 是 wire-format/parser 选择，不是服务身份；[`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L20-L38) 只将 `third_party/Lumine2/client/.venv` 作为可选依赖路径。审计没有在 `third_party/Lumine2/client` 找到可读源码。因此当前状态应称为：**OpenAI-compatible HTTP + Lumine2 action parser + UGA 输入执行器**。

建议保留 MCP/攻略/观测/安全/模型编排接口，抽出 `Lumine2Delegate` 和会话路由，使核心包不再导入开发 CLI；待拿到并锁定原生 Lumine2 客户端/服务版本后，再替换 HTTP/wire 适配层。大模型继续只负责高层任务规划/调用 MCP，本地 Lumine2 只负责有界的局部跟踪；输入与验收仍由 UGA 主机独占。

本审计为静态核对，不控制游戏、不启动服务/请求模型、不重跑测试、不读取密钥、不改其他文件。共享交接记录为 [`UGA-无人值守视频跟跑交接-20261213.md`](../handoff/UGA-无人值守视频跟跑交接-20261213.md)。

## 范围与数量

以下为项目目录 `F:\UGA` 的匹配文件数（虚拟环境未计入项目源码数量）：

| 范围 | 数量 | 说明 |
|---|---:|---|
| 独立 `modules/**/*` | 0 | 未找到独立 `modules/` 源目录；主 Python 包为 `uga/` |
| `uga/**/*.py` | 125 | 主包，多代游戏控制、视觉、模型和安全模块并存 |
| `scripts/**/*.py` | 32 | CLI、MCP 客户端、评测与专项实验入口 |
| `tests/**/*.py` | 114 | 离线测试文件；并非 114 项实机验收 |
| `configs/**/*` | 5 | 3 个路由/模型配置 JSON + 2 个 Basalt totals 统计 JSON；没有独立 Lumine2 配置文件 |
| `guides/**/*` | 12 | `guides/follow` 4 文件（2 条攻略及 2 份 sidecar），另有 pack、route、waypoint、文本攻略 |
| `inexhaustible-rivers` | 39 blocks | 侧车状态：25 `reference`、6 `historical-local-only`、3 `verified-historical`、3 `unverified`、2 `handoff` |
| `artifacts/video-guides-20261207/BV1KBxS6DEAC/**/*` | 425 项 | 混合帧图、图集、分析脚本/元数据，不是 425 张图片；没有独立 `assets/**/*` 命中 |
| 指定报告路径 | 原先不存在 | `docs/audits/` 尚未存在；本次新建报告，不覆盖旧报告 |

核心跟跑入口在 [`uga/mcp_server.py`](../../uga/mcp_server.py#L640-L796)（9 个 MCP tools、MCP `2024-11-05`、服务名 `uga-lumine2`）、[`scripts/mcp_follow.py`](../../scripts/mcp_follow.py#L1-L15)（默认只读的独立 stdio MCP 客户端）及 [`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L494-L583)（开发态 API director CLI）。仓库原 GUI 入口 `python -m uga harness` 是不同的 Lantern/Kaeya 本地 Harness，不等于本次视频跟跑程序；见 [`README.md`](../../README.md#L1-L18)。

## 哪些能复用

1. **窗口、截图、输入和并发保护（直接复用）**：[`uga/windows.py`](../../uga/windows.py)、[`uga/native_capture.py`](../../uga/native_capture.py)、[`uga/native.py`](../../uga/native.py#L1-L8)、[`uga/controller_lease.py`](../../uga/controller_lease.py#L1-L47)、[`uga/session.py`](../../uga/session.py) 形成 UGA 端唯一目标窗口、帧采集、键鼠注入、F8/前台检查、共享输入 lease 和证据目录的基础。继续由这一层独占实际 OS 输入，不要让新接入的 Lumine2 运行时另外启动键鼠控制器。
2. **模型/动作边界（复用接口，替换传输实现）**：[`uga/lumine2_protocol.py`](../../uga/lumine2_protocol.py#L1-L25) 解析 Lumine2 action 格式并映射至 UGA `Chunk`；明确拒绝 Alt/Tab/Caps/Pause/Win、急停保留键 F8、超出单批 900 像素/5 滚轮档等不可执行动作。 [`uga/agent.py`](../../uga/agent.py#L1-L6) 提供逐帧决策闭环；[`uga/executor.py`](../../uga/executor.py#L1-L18) 提供受限动作接口；[`uga/model_routing.py`](../../uga/model_routing.py#L1-L7) 区分路由 wire format 与服务身份，并只在可恢复的 transport 不可用时尝试 fallback。
3. **视频跟跑数据（复用，但保持“参考”语义）**：[`uga/follow_guide.py`](../../uga/follow_guide.py#L69-L127) 把普通路线和 `.follow.json` 侧车组合，参考帧 ROI 被限制为 reference-image 坐标；[`uga/guide_trajectory.py`](../../uga/guide_trajectory.py) 与参考图片用于局部路径比较。最新 MCP 样本把 `river-blueprint-stairs` 标成第 9/39 阶段、`status=reference`，含 7 个参考图项；不能把静态视频帧或旧现场截图当成当前到达证明。参考图载入限制为项目内相对路径，见 [`uga/mcp_server.py`](../../uga/mcp_server.py#L102-L118)。
4. **可复用的观测**：[`uga/observation.py`](../../uga/observation.py)、[`uga/quest_hud_ocr.py`](../../uga/quest_hud_ocr.py)、地图/小地图匹配可提供 HUD、任务标记、地形与移动佐证；必须将 OCR 和标记方向当作不确定观测，并继续由高层决策确认阶段。
5. **可复用测试面**：[`tests/test_lumine2_protocol.py`](../../tests/test_lumine2_protocol.py)、[`tests/test_agent.py`](../../tests/test_agent.py)、[`tests/test_mcp_server.py`](../../tests/test_mcp_server.py)、[`tests/test_mcp_follow.py`](../../tests/test_mcp_follow.py)、[`tests/test_director_newapi_lumine2.py`](../../tests/test_director_newapi_lumine2.py) 覆盖 wire parser、schema、预览、动作释放、MCP 调用、路径/位移证据与 session 行为。它们多数为 mock/fixture 测试，不替代目标机器上的原生服务、Qoder 连接或整任务验收。

## 历史试验与不应当作当前产品能力

- 这是一个**累积实验树**而非单一 Harness：`uga/lantern_*`、`uga/story_*`、`uga/gs_*`、`uga/p28_*`、`uga/oasis_*`、`uga/follow*` 和 `uga/director_*` 涵盖独立游戏 GUI、凯亚剧情、GameScaling、P28 视频路线、绿洲寻箱、旧式跟跑及 API director。它们的成功判据、依赖和控制器并不等价；最小迁移不应整体搬入。
- README 明确记载：P28 记录含主代理监督及战斗交接，不是无人值守全程；凯亚 GUI 实测止于开场/首句，不包含完整路线或剧情终结；旧绿洲寻箱的 JSON/raw/file 臂分别记录 0/4、0/1、0/4 未到达闭环。见 [`README.md`](../../README.md#L16-L36) 与 [`README.md`](../../README.md#L79-L110)。这些是历史实验和失败样本，可复用来设计回归条件，不可包装成 Lumine2 跟跑验收。
- [`guides/packs/`](../../guides/packs/) 的 v2 pack/review 和 `uga/video_guide_compiler.py` 是另一条预处理链；当前 MCP 运行时明确加载 `guides/follow/<id>.json` 及其 `.follow.json` sidecar，而非直接执行 v2 pack。当前可发现的 follow guide 是 `inexhaustible-rivers`（39 blocks）与 `grinn-npc-short`（3 blocks）。
- 没有独立 `assets/` 目录命中。实际图片分散在 `artifacts/video-guides-20261207/...`、`artifacts/follow-validation-*` 和运行日志中，属于静态指南帧、当前 run 辅助帧或历史证据，不是统一、可发布的资产包。

## MCP → 模型 → 输入安全链

### 已实现的链路

- 外部 Harness/大模型作为 MCP client，通过 stdio 请求本地 `uga.mcp_server`；MCP tools 包含列窗、选 PID/HWND、观察、查攻略、启动/委派 Lumine2、执行受限 UGA action、查看状态和停止（9 项）。MCP server 输出 `structuredContent` 和可选图像，不负责证明任务已完成。
- `start_lumine2` 获得 session lease、先重置 Lumine2 服务端上下文，再取得 action lease 做 BetterGI 并发控制检查、确认精确可见游戏窗口和前台状态，创建 `NativeInput`。默认 movement route 来自 `UGA_LUMINE2_BASE_URL` / `UGA_LUMINE2_MODEL`，缺省 `http://127.0.0.1:18101/v1`、`Lumine2`、`lumine2_movement`；此 MCP 路径没给 route 配置 API key。见 [`uga/mcp_server.py`](../../uga/mcp_server.py#L433-L505)。
- 每次 `delegate_lumine2` 限 1–8 批（默认 6），可另加 W/A/S/D 白名单；Lumine2 输出先经 parser/agent/executor 验证，再由 UGA 原生驱动执行。delegation 限制相机增量 120px，分批重观测、记录 minimap/任务标记证据；“动作发送”与“已移动”分开记录，返回 `success_verified=false`。见 [`uga/mcp_server.py`](../../uga/mcp_server.py#L507-L580)、[`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L203-L371)。
- 另有直连双模型 CLI：主路由默认 `http://127.0.0.1:3425/v1`、`tools`，移动路由默认 `http://127.0.0.1:18101/v1`、`lumine2_movement`，可选 fallback；fallback 协议必须匹配，路由回执保留配置模型名。它是开发态入口并非 MCP server 的主模型；见 [`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L375-L479) 与 [`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L494-L579)。
- [`uga/model_adapter.py`](../../uga/model_adapter.py#L1-L5) 的 HTTP 约束注明 loopback/私有 IP 才可用明文 HTTP，公网须 HTTPS；没有显式凭证就不发送 key。主模型设置模块 [`uga/director_config.py`](../../uga/director_config.py#L1-L4) 使用 Windows DPAPI CurrentUser，公开回执只给 credential 是否配置，不导出内容。此次没有读取 `.private`、环境变量或任何实际密钥。
- 独立客户端 [`scripts/mcp_follow.py`](../../scripts/mcp_follow.py#L1-L15) 默认只读，即便请求携带 ops 也忽略；要执行必须显式 `--execute`。它强制 action 不重新聚焦、检查目标/HUD/map/HP/输入占用/并发控制器，按轮复看，并在结束时 stop、核实状态、物理键盘松开和子进程正常退出；不在 handoff 或不确定状态后盲目续发。代码细节见 [`scripts/mcp_follow.py`](../../scripts/mcp_follow.py#L285-L372)、[`scripts/mcp_follow.py`](../../scripts/mcp_follow.py#L375-L515)。

### 必须在迁移时收紧的缝隙

1. MCP tool schema/handler 中 `start_lumine2`、`delegate_lumine2` 的 `focus_once=true` 默认值，以及 `delegate_lumine2` 的 `execute=true` 默认值，意味着绕过 `mcp_follow.py` 的 Harness client 若漏传参数，server 本身可能按默认值执行动作/初次聚焦；`execute_uga_action` 本身就是执行型工具，并默认 `focus_once=true`。`mcp_follow` 的默认只读不能替代 MCP server 的安全默认值。建议委派工具默认 `execute=false`，所有工具默认 `focus_once=false`，真实动作需要调用方显式授权和明确执行标记；避免由上层模型单独决定前台抢焦。
2. `MCPServer` 公布 JSON Schema，但 `tools/call` 没有统一 schema 校验器；各 handler 分散验证，像 `start_lumine2` 只取已知字段，未拒绝所有额外字段。迁移时在 dispatch 边界统一校验类型、未知字段、数值范围、timeout/deadline 与状态机前置条件。
3. 当前 guide gate 主要确认 block 没有 blocked prerequisite 且 `available_actions` 至少有一种非只读动作（[`uga/mcp_server.py`](../../uga/mcp_server.py#L323-L345)）；它没有将该阶段的 `available_actions` 与实际调用的 MCP action kind 做强类型绑定。sidecar 中 `reference` / `historical-local-only` 可以可运行，不代表当前现场证据已满足。建议执行门按 block kind/action type 明确白名单，并要求新鲜前置证据；涉及消耗、机关、战斗、确认框继续人工 handoff。
4. [`scripts/director_newapi_lumine2.py`](../../scripts/director_newapi_lumine2.py#L1-L6) 明确是“without authorization files”的 developer mode。部署边界不能把本地 loopback、任务 prompt 或 MCP tool schema 当作用户授权；须由 Harness 的安全层管理何时准许输入。
5. 交接指出 Qoder 常驻 MCP 连接上次返回的观测缺少新版本 `quest_marker_hint/template_score`，可能未加载最新 stdio 进程；需重连后从 `observe_game` 验证，不要改全局 Qoder 配置。当前源码存在工具定义，不等同于当前 Qoder 连接已经验证。

## 推荐的最小原生 Lumine2 迁移

1. **先固定基线、不搬实验树**：使用当前 `mcp_server`、`mcp_follow`、`follow_guide`、`observation`、`session`、`native`、`controller_lease` 和相关测试；保留现有 39-stage guide/status 仅作资料。不要把 Lantern、GameWorld、P28、Oasis、BetterGI 自动战斗/传送实验作为迁移依赖。
2. **获取并锁定真源**：把原生 Lumine2 客户端/SDK/服务接口版本、许可和部署方式核实后再 pin。当前没有 `third_party/Lumine2/client` 源码可审；不能凭目录字符串或 action 格式宣称本地服务确为原生模型/SDK。增加可审计的 endpoint/model/runtime identity 与健康/版本回执。
3. **拆出运行核心**：将 `Lumine2Delegate`、route/reset/context 管理从 `scripts/director_newapi_lumine2.py` 拆入清晰的 `uga` runtime/service 模块；脚本只保留参数解析。保留外部 API 模型在 Harness/Qoder 一侧做高层任务和 MCP 选择，本地原生 Lumine2 仅做受限低层闭环。优先复用 native Lumine2 调用 API；如果最终仍必须 OpenAI-compatible HTTP，则产品名/日志必须准确标成 compatibility adapter。
4. **保持唯一的输入与证据权威**：原生 client 只返回动作提案；由 UGA parser + action policy + PID/HWND/foreground/F8/共享 lease + release ledger 验证并执行。每批动作结束马上松键、捕获新帧，独立估算位移；模型的 done、MCP 的正常返回、走路按键、任务距离 OCR 或攻略参考帧均不能等同任务成功。
5. **先修安全默认再接外部 MCP**：MCP 直接工具默认只读、不聚焦；统一 JSON Schema 验证和显式授权；严格 block→action-kind/前置证据映射。未知 state、失焦、执行/释放结果不确定、拒绝/handoff、参考图缺失，一律停止而不重试。API 密钥继续只在 Harness 凭据层/DPAPI 管理，不复制进 guide、MCP receipt 或日志。

## 迁移验证矩阵（验收门槛，不是已完成项）

| 层 | 最小验证 | 已有证据/限制 | 当前结论 |
|---|---|---|---|
| 原生 Lumine2 身份与协议 | 固定真实客户端/服务版本；请求、reset、响应、图像输入、模型 identity 和失败超时均有非敏感回执；与 `lumine2_protocol` 做 golden fixtures 对照 | 现有 parser 与端点格式有单测；未找到 vendored client 源码，未验证原生客户端/模型 identity | **未验收** |
| 双模型/跨 Harness | Qoder/API 大模型能查 guide、观察、委派本地 Lumine2；重连后确认 9 tools 和新观测字段；记录两个模型的实际身份，fallback 仅按允许条件触发 | MCP 与独立客户端的离线测试、历史 stdio 记录存在；交接报告 Qoder 常驻连接可能是旧进程 | **部分验证，Qoder 最新连接未验收** |
| 安全输入 | 默认 preview；显式授权后仅精确 PID/HWND；并发 lease、BGI 检查、失焦/F8、取消/异常均立即 release；确认硬件键状态为空 | 代码与 mock tests 覆盖；最新一条真实操作仅能证明短步执行和清理 | **保护逻辑有基础，完整压力/故障测试未验收** |
| 视频攻略 | 39 blocks 全量 schema/ref 文件校验；每阶段新鲜截图前置检查、可走地面/地形以及精确 action gate；静态参考图不能替代 arrival evidence | `river-blueprint-stairs` 是第 9 阶段 `reference`，有 7 项参考图；现地/路线仍未到站验证 | **当前阶段未验收** |
| 跟踪移动 | 对无标记/屏外箭头、遮挡、角落/楼梯/窄边做离线 replay 和授权短步；确认 `player_translated` 与新截图相符 | 交接记录指出模型曾持续转镜/空动作；一次短 W 步的位移无法独立确认 | **未验收自主寻路能力** |
| 机关/交互与恢复 | F prompt 与实体匹配后一次交互；机关前/中/退出三态可确认；镜面和任务阶段后置条件逐项复核；拒绝/未知必须 handoff | 侧车仅 3 个 `verified-historical` 阶段；历史局部证据不等于本次状态，其余多数为 reference/local-only | **仅局部历史验收，当前 run 未验收** |
| 完整任务结束 | 从当前 9/39 阶段继续分块推进至战斗、拾取、归还、过场、回城；最后同一新鲜画面匹配任务标题及绿色“任务完成” | 最新 [`follow-3cee9ecq/summary.json`](../../artifacts/qwen4-quest-runs/mcp/follow-3cee9ecq/summary.json#L1-L11) 为单次操作完成，`success_verified=false`、`release_verified=true`；本地 OCR 偶有错字 | **未完成，不能宣称成功** |
| 回归与发布 | 按重构后 commit 对 114 文件测试集分层运行；复核完整测试日志、模型服务兼容、stdio clean exit、游戏安全中止与发布包内容 | 交接记录引用 232 项综合定向测试通过、独立客户端 45 项通过；本次未重跑，旧结果只适用于记录中的源码截面 | **仅引用历史测试，不视为当前迁移验收** |

## 结论

可迁移的是 UGA 的输入/观测/lease、安全 parser、MCP/guide 数据接口及其测试；不应整体搬迁旧 Harness、特定任务自动化和未经验收的实验。进入“原生 Lumine2”阶段的首要未完成项是获取真实原生运行时并做身份/协议验证，其次是收紧 MCP 默认执行权限与 guide action gate，最后才是受控实机逐阶段验收。依据现有证据，跨 Harness 联通有原型和局部实机动作证据；自动完成当前《不可使一切江河干涸》任务、原生 Lumine2 客户端集成和无人值守全流程均**未完成**。
