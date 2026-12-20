# MCP 跨 harness 可移植性与安全审查（2026-12-13）

## 结论摘要

**可以把 `uga.mcp_server` 作为本机 stdio MCP server 接入 DSH/Qoder；但不能把现有 `scripts.mcp_follow` 的保护误认为 MCP server 自身的保证。** UGA 服务提供标准 newline JSON-RPC 工具调用、图像 content block、目标窗口校验、Windows OS 文件锁，以及长会话内的 Lumine2 委派；这为 DSH 接入提供了可用起点。它仍是 **Windows + 单一 UGA checkout** 的实现，并非跨操作系统或跨安装路径通用服务。

最高优先级的风险是：MCP 取消通知被忽略；长时间同步工具调用阻塞 stdio 读取；服务进程被强制终止时 Python 清理不能保证执行；`stop_lumine2` 即使未能确认释放，也会清空会话并释放会话锁。与此同时，一些关键保护（物理按键检查、每次动作前的状态审查、停止后物理释放验证）位于可选 CLI 客户端 `scripts.mcp_follow`，直接连原始 MCP server 的 DSH/Qoder agent 不会自动得到这些检查。

## 分级发现

### P0 — 取消/超时与输入释放尚未形成可靠的服务端闭环

- `uga/mcp_server.py:736-769` 将 `notifications/cancelled` 与初始化通知一样直接忽略；`tools/call` 在同一调用栈同步执行。`serve()` 在 `uga/mcp_server.py:771-789` 逐行处理消息，因此一个长 `delegate_lumine2` 运行期间无法读取后来到达的取消通知。MCP 客户端发取消消息并不等于停止模型请求或阻止后续输入。
- 客户端超时仅在 `scripts/mcp_follow.py:116-123` 将 request id 记为 late 并抛错；这能避免把迟到响应误作下一条调用的响应，但不取消正在运行的服务端工作。`close()` 先等 10 秒，再 terminate、再等 5 秒，最后 kill（`scripts/mcp_follow.py:178-200`）。若服务仍在同步动作/模型调用中，强制进程退出不能保证执行 `NativeInput.release_all()`。
- 更直接的锁/状态问题：`MCPController.stop_lumine2()` 即使 `release_all()` 报错或 `driver.held` 仍非空，仍执行 `self.session = None` 并退出 session lease（`uga/mcp_server.py:614-633`）。错误会返回给客户端，但持键不确定时另一个同目录服务可随后取得会话锁。`NativeInput.release_all()` 会吞掉 OSError/RuntimeError（`uga/native.py:204-209`）；虽然失败时通常仍可从 `held` 看到待释放键，服务却不保留“必须人工恢复/禁止重新启动”的锁定状态。`NativeInput.press()` 还在系统 key-down 调用成功返回后才登记 `_held`（`uga/native.py:171-186`），异常发生在系统已收键但本地未记录时存在释放盲点。
- `tests/test_mcp_follow.py:730-755` 覆盖迟到响应与强制终止，但都是模拟进程/队列行为，没有证明取消正在工作的真实子进程后 key-up 确实送达；已有 CLI 清理测试是有价值的（`tests/test_mcp_follow.py:627-648`），但不覆盖原始 MCP 服务的取消路径。

**建议修复/验收：** 让 stdio reader 可在执行中的请求期间接收取消通知，按 JSON-RPC request id 将取消令牌传入模型请求、agent 和动作执行；取消后停止新动作，在仍持有输入互斥锁时释放并核对输入。若无法确认释放，保留会话/故障锁定状态，拒绝新 session，并要求明确恢复，而非清空 session 后放锁。新增真实子进程测试：调用阻塞工具、并发发 `notifications/cancelled`、确认取消传播、所有键释放且不再发出动作；另测释放失败时锁仍阻止第二进程启动。强制终止只能是最后兜底，且不能报告“释放已验证”。

### P1 — 直连 MCP 会绕过 CLI 客户端的重要安全检查

- `scripts/mcp_follow.py:265-283` 的 `native_state()` 会检查目标窗口是否前台、任一物理按键是否按住，以及是否有竞争控制进程；`check_native()` 对未知/非空状态 fail closed。执行路径在每个动作前调用 `lumine2_status`、重新核对物理状态并观察新帧（`scripts/mcp_follow.py:441-478`），停止后还核对 server status 和物理按键（`scripts/mcp_follow.py:482-503`）。
- 原始 MCP server 的启动路径却只调用 `_preflight()`，它检查的是 BetterGI 进程（`uga/director_native.py:108-113`），并未做 `native_state()` 的全键盘物理状态检查。`MCPController.start_lumine2()` 在 target 前台检查、session setup 中有本地 guard（`uga/mcp_server.py:433-506`），但这些不是 CLI 的完整检查。直接由 DSH/Qoder 调 `start_lumine2`、`execute_uga_action` 或 `delegate_lumine2`，不会经过 `scripts.mcp_follow.run()` 的上述额外门槛。
- 当前 `scripts.mcp_follow` 是“发起 MCP 请求的批处理客户端”，不是 MCP server 的中间安全代理；如果 DSH 将 `uga.mcp_server` 注册为 stdio 工具，CLI 中的防护不会自动附着到 DSH 的每次工具调用。

**建议修复/验收：** 把所有不可省略的前置条件移入 server 端：目标身份/前台状态、全局物理输入、冲突控制器、session 状态、动作收据和释放后检查均由服务端自己实施；wrapper 可作为第二道防线而非唯一防线。对原始 `MCPServer.handle()` 加测试，模拟按键已按、竞争控制器、目标失活/身份改变、释放不确定，确保服务端不派发或不允许继续。特别验证 DSH/Qoder 直接调用与 `mcp_follow` 包装调用的行为一致。

### P1 — 截图有时间戳，但没有绑定到后续动作的新鲜度协议

- `_observation()` 读取游戏帧并写 `captured_at`（`uga/mcp_server.py:141-155`）；模型委派配置的 `max_observation_age_s=6.0` 只约束内部 Lumine2 agent（`uga/mcp_server.py:481-484`），不是外部 API 大模型拿到一张截图后思考一段时间再发工具调用的期限。
- `scripts.mcp_follow.check_observation()` 只核对 target、HUD、地图和 HP，并不读取/校验 `captured_at`（`scripts/mcp_follow.py:285-296`）。批处理脚本确实在每个动作前重新 observe（`scripts/mcp_follow.py:461-478`），但 DSH/Qoder 逐工具对话时，服务端没有 `observation_id`、单调时钟年龄校验或一次性消费机制；`execute_uga_action` 参数也不要求所依据的观察版本（`uga/mcp_server.py:582-599, 672-686`）。因此旧截图可能被外部模型用来授权新动作。

**建议修复/验收：** 让观察工具返回服务端生成的 `capture_id`、target 和单调时钟时间；所有输入工具必须引用最新且未消费的 capture_id，超过小而明确的 max-age 即拒绝，并在动作前再次验证同一 target 仍有效。测试过期帧、不同 target 帧、重复消费、观察后窗口失焦以及长模型推理后的动作都不发送按键。`captured_at` 的墙钟字段可留作审计，但不应作为唯一新鲜度依据。

### P1 — 互斥是真正的跨进程 OS 锁，但作用域是同一 Windows 文件路径

- MCP 每次动作经 `CONTROLLER_LEASE_PATH` 获得 `ControllerLease`（`uga/mcp_server.py:268-276`）；`start_lumine2` 持有 `SESSION_LEASE_PATH` 到 stop/close（`uga/mcp_server.py:433-455, 614-638`）。锁实现使用 Windows `msvcrt.locking` 对文件首字节加非阻塞 OS 锁（`uga/controller_lease.py:14-45`），这是优于仅进程内 mutex 的设计。
- 两个锁路径位于 UGA 项目根目录下的 `artifacts/director-runtime`（`uga/director_native.py:28-33`；session 锁在 `scripts/director_newapi_lumine2.py:40-42`）。同一主机、同一 checkout/同一锁文件路径的进程能协调；Qoder/DSH 若各自指向不同复制目录、打包副本或容器/远程主机，就不会共享这把锁。`msvcrt` 也意味着这不是跨操作系统实现。
- 在审阅的 MCP 测试中未找到两个真实进程争用同一锁、不同安装路径隔离或崩溃后输入状态的测试；现有 director 测试多数注入替身 lease（如 `tests/test_director_newapi_lumine2.py:83,134-167`）。

**建议修复/验收：** 明确部署拓扑：若多个 harness 共享一台 Windows 游戏主机，使用有 ACL 保护的主机级固定 runtime lock 路径，而非随 checkout 改变；若是远程/跨主机则需单一控制服务或租约服务，不能依赖本地文件锁。抽象跨平台 lease，定义进程异常退出、锁遗留与人工恢复语义。新增多进程竞争测试及“两个不同 checkout 连接同一游戏主机”的部署验收。

### P1 — 初始化版本字段不足以识别旧 stdio 进程或后端未就绪

- MCP `initialize` 总是返回协议 `2024-11-05`、固定 server name 和固定 `version=0.1.0`（`uga/mcp_server.py:744-747`）；`ping` 只返回空对象，工具清单没有健康检查工具（`uga/mcp_server.py:748-751, 640-691`）。
- `StdioMCP.initialize()` 要求协议版本与 server name 匹配，并检查工具清单基本形状，但不验证 `serverInfo.version` 或工具 schema 版本/哈希（`scripts/mcp_follow.py:143-157`）。`start_lumine2()` 会重置 Lumine2 上下文并检查 reset 回执（`uga/mcp_server.py:459-464, 481-496`），但没有显式查询模型服务 `/health`、`busy`、engine/model readiness。
- 交接记录称常驻 Qoder MCP 最近一次输出缺少新字段，怀疑连接仍是旧进程，并建议重连后核实；这是待核实项而非旧进程已被证明的结论（`docs/handoff/UGA-无人值守视频跟跑交接-20261213.md:21-23, 49-59`）。固定版本字符串无法帮助排除此类问题。

**建议修复/验收：** 生成真实构建/协议版本与工具 schema 指纹；增加只读 `health/status` 报告 UGA build、目标/会话状态、Lumine2 endpoint readiness、model/engine/busy 与最近一次 reset 结果。不要仅用 `ping` 表示可执行。测试旧 serverInfo、schema 漂移、模型服务未启动/忙碌/reset 失败；验证 Qoder 和 DSH 重连后确实报告新 build id。

### P2 — 启动器与运行环境耦合，不能直接视为通用部署配置

- `scripts.mcp_follow.StdioMCP` 固定执行 `<repo>/.venv/Scripts/python.exe -B -X utf8 -m uga.mcp_server`，并将 cwd 固定到当前 checkout（`scripts/mcp_follow.py:72-94`）；仅删 `PYTHONPATH`、`PYTHONHOME`，其余环境变量继承（`scripts/mcp_follow.py:80-89`）。这是当前仓库本机 Windows CLI 的可控启动器，不是可搬迁安装器。源码依赖 Windows HWND、Win32 native input/capture 与 Windows 锁（`uga/windows.py:72-78`, `uga/session.py:48-65`, `uga/controller_lease.py:22-45`）。
- DSH 连接现有 stdio MCP 时，可配置 `transport: stdio`、`command`、`args`、`env`、`cwd`；部署时必须将这些指向安装后的 UGA Python/工作目录，不能照搬本仓库的硬编码路径。若 UGA 进程继承 harness 环境，环境变量也应按最小权限明确 allowlist；本审查没有读取环境变量或任何凭证。

**建议修复/验收：** 独立 launcher/config，使用显式 Python executable、args、cwd、受控 env allowlist；清楚声明 Windows-only 与依赖/版本。用全新 profile 分别从 Qoder 与 DSH 通过 stdio 启动，确认 stdout 只有 MCP JSON-RPC、诊断仅走 stderr，关闭 harness 后子进程正常结束。

### P2 — 图像结果通道已实现，但缺少目标 harness 的端到端验证

- 服务端将图像编码为 `image/jpeg` MCP image block（`uga/mcp_server.py:54-58`），`tools/call` 同时返回文本、可选图片及 `structuredContent`（`uga/mcp_server.py:753-765`）。这比只回传文件路径更适合有视觉能力的宿主。
- `scripts.mcp_follow` 能校验 base64、支持 JPEG/PNG/WebP 并保存证据文件（`scripts/mcp_follow.py:159-176`）；测试验证模拟响应中的图像被保留（`tests/test_mcp_follow.py:705-714`）。这些是 mock/客户端证据，不等同于 DSH 或 Qoder UI/模型实际收到并能查看图片。该客户端最终只返回 `structuredContent` 字典（`scripts/mcp_follow.py:174-176`），图像留在本地证据目录，不会自动转发给另一个 harness。

**建议修复/验收：** 对 DSH/Qoder 的直连 stdio 路径做真实无游戏风险的图像回环测试，确认 image block 到达宿主并作为图像而非 base64 文本显示；同时设置最大图像字节/尺寸与响应上限，验证错误 MIME、无效 base64 和超大参考图安全拒绝。若使用 `mcp_follow` 做二层代理，须明确图像回传 API，否则不要假设它把图片提供给外层模型。

## 已有正向设计与覆盖

- PID:HWND 的格式和范围经校验；选择目标时再检查可见标题和 `YuanShen.exe` 进程（`uga/mcp_server.py:295-313`）。启动 session 会重新确认同一 PID/HWND 是可见游戏窗口并检查前台（`uga/mcp_server.py:464-477`）；`WindowsDesktop.is_active()` 还复核 HWND 当前所属 PID（`uga/windows.py:106-113`）。因此 target 绑定基础较好，但建议仍为每次动作绑定 observation/session id。
- 动作字段有明确 allowlist/边界，工具 schema 拒绝额外字段（`uga/mcp_server.py:194-246, 640-691`）；引导阶段受阻/只观察阶段不会直接执行（`uga/mcp_server.py:323-345`）。
- wrapper 默认只读；执行必须显式 `--execute`；输入完成后会尝试 stop、检查 MCP status、物理按键并要求进程正常退出（`scripts/mcp_follow.py:375-514`）。应把这些服务级保证补齐，而非移除 wrapper 的纵深检查。

## 测试与交接证据边界

- 审阅了 `tests/test_mcp_server.py` 与 `tests/test_mcp_follow.py`，未运行测试（本审查不启动服务、模型或游戏）。它们覆盖初始化/工具清单、输入校验、前后台/HP/map 预条件、状态错误清理、图像回执、timeout late response、强制关闭；`test_mcp_follow.py` 文件头明确其为 mocked process/model/native input、in-process MCP dispatch（第 1 行）。
- 2026-12-13 交接报告记录了 232 项定向测试通过、独立客户端 45 项通过，以及一次真实短步执行后 release_verified=true（`docs/handoff/UGA-无人值守视频跟跑交接-20261213.md:33-43`）。这些是交接中的历史验证记录，本次未重跑。
- 仍缺关键验证：MCP 取消通知穿透长请求、释放失败不放锁、真实双进程互斥、从不同 harness/不同安装路径启动、Qoder 与 DSH 的真实图像回传、动态版本/健康状态识别，以及“原始 MCP 直连”与“`mcp_follow` 包装”安全策略一致性。

## 推荐实施顺序

1. **先修服务端输入状态闭环与取消传播**，尤其是释放失败时禁止释放 session lease；补双进程和真实 stdio 子进程测试。
2. **把 CLI 侧必要安全检查下沉到 server**，再加入 capture_id + TTL 绑定，避免外部模型使用过期观察。
3. **稳定锁作用域与部署 launcher**：单主机共用受控 runtime lock，跨平台/跨主机则转为单一控制服务；配置化 command/cwd/env。
4. **加入动态 build/schema 与后端健康工具**，解决旧连接和模型就绪不可观测问题。
5. **完成 Qoder、DSH 两端真实 stdio 图像回环与冷启动/关闭验收**；不以 mock 或单次本机客户端运行替代跨 harness 验收。
