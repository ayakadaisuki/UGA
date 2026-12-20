# Qoder 接入 UGA 测试交接

## 可直接发给 Qoder

> 以本机 UGA 项目为工作区。你通过 `uga-lumine2` 的 `uga_live` 担任总指挥，使用同一条连接读取视频参考和当前画面，异步委派原生 Lumine2，按实际变化决定何时接管、纠错和交还。遵守本轮用户给出的实测范围。结束时关闭自己打开的会话，回报 `run_dir`、原指令、第一批真实动作、转镜前后画面、判断依据和释放状态。无需修改源码。

## 当前入口 0.2.0 · upstream-live-v10

1. 用项目 Python 执行 `scripts/prepare_lumine2_upstream.py`，从本地 Lumine2 Git 提交 `cebe9b4d` 导出并校验独立客户端。推理端使用 `python -m sash.server`，本次 `http://127.0.0.1:18101/health` 返回 `engine=sash`、`max_len=32768`，无 `camera_protocol`。旧版命名镜头服务与原生协议不兼容。核对 `uga_live` 的 `{"op":"status"}` 返回 `movement_revision=upstream-live-v10` 和两个 `model_sources`。只见旧工具或旧版本时重连项目 stdio 启动器。`lumine2_status` 查询的是另一个兼容入口。全程使用同一条连接。
2. 仅观察时可用 `{"op":"open","task":"不可使一切江河干涸","focus_once":false}`。首帧附攻略步骤、参考图索引和具名锚点。`{"op":"view","reference_index":13,"ocr":true}` 在 `river-upper-79m-start` 追加 15:49 视频帧，第一图一直是当前实景。核对参考图的 `source`、`available` 和 `timestamp`。原版客户端要求同名游戏只有一个可选进程，实际执行时会尝试聚焦游戏。
3. 观察默认返回 960 宽预览、完整尺寸 JPEG 路径和增量事件。`image:"path"` 供可读本地图片的客户端使用，`image:"full"` 供精看文字或机关，`image:"none"` 免截图。`ocr:true` 读取追踪栏，`compare:true` 和上一张指挥截图比较小地图。`status` 只查状态，`since` 可以重新取事件。需看清现场时直接读取 `local_image.path`。帧内可能带 UID。
4. 到 79 米上层平台时，按视频 V1-030/031 先委派小模型主动看路。`delegate` 的 `objective` 说明地标和预期变化，`steps` 由指挥选择，省略或 0 代表连续运行。原版小模型每次请求收到本帧任务徽标提示和原生 JPEG。提交后能立即 `view`，首张图可能早于首个动作。按 `last_run.epoch` 核对 `active`、`returned`、`executed`、`receipt` 和下一张实景。按现场决定 `follow_block`。
5. `{"op":"takeover","image":"none"}` 撤回委派。大模型替代原生模型时调用 `native` 或带 `replies` 的 `takeover`。`replies` 为有序字符串数组，每项是一块原版 `<|action_start|>…<|action_end|>` 回复。客户端负责解析、连续执行和松键。v10 已移除单独的 `camera`、`key` 和 `click` 操作。传送由指挥用 `teleport` 和攻略具名 `target_name` 选择，落地后再看任务栏和地标。出现 `observation_error` 时先核对回执与新图，避免重复提交。
6. `{"op":"close"}` 后核对 `inputs_released:true`、`active:false` 和空键鼠。`events.jsonl`、`view-*.jpg`、原生批次和 `stop.json` 记录在 `run_dir`。本机也支持由用户指定的 API 通过[独立指挥脚本](../scripts/lumine2_director.py)调用同一分派函数。API 会话与 MCP 控制会话互斥。凭据仅用本机 DPAPI 配置，禁止写进提示、报告或日志。见[实机指挥记录](handoff/UGA-实机指挥-20261215.md)。

## 连接状态

本机 Qoder Desktop 0.6.9 使用 `%USERPROFILE%\.qoder\settings.json`。已在原有 `mcpServers` 中添加 `uga-lumine2`，保留其他配置，默认权限与逐次确认策略不变。项目级配置也生成到 `.qoder/settings.local.json` 供 Qoder CLI 使用；生成器另提供完整片段 `qoder-mcp.json`。现有项目 `.mcp.json` 未修改。

在 Qoder 桌面版选择本机工作区 `F:\UGA`，到 **扩展 → 连接器** 检查 `uga-lumine2`。如旧任务没有加载工具，先开新任务，必要时再重启 Qoder。已有同名服务时无需重复添加。单独使用 Qoder IDE 时，入口为 **Qoder IDE Settings → MCP → My Servers**。

## 连接配置

```json
{
  "uga-lumine2": {
    "type": "stdio",
    "command": "F:\\UGA\\.venv\\Scripts\\python.exe",
    "args": ["-I", "-B", "-u", "-X", "utf8", "F:\\UGA\\scripts\\qoder_uga_mcp.py"],
    "cwd": "F:\\UGA",
    "protocolVersion": "2025-11-25",
    "timeout": 300000
  }
}
```

这是放在既有 `mcpServers` 下的一项，不要覆盖整份 Qoder 设置。也不要配置 `trust` 或批量 `alwaysAllow`。首次调用时按 Qoder 提示逐项确认工具权限。

启动包装器使用当前 UGA 虚拟环境，在任何工作目录都切至 `F:\UGA` 后才启动 stdio MCP 服务。MCP 启动/探测不会调用模型、截图、选择窗口或操作游戏。协议层支持 2024-11-05 到 2025-11-25，并为未知客户端版本回退协商；保留既有客户端使用的 `structuredContent` 回执。

## 历史记录 · 以下为 v7 等旧版测试资料

以下步骤、限制和判定只用于复查旧记录。当前会话按文首 `uga_live` 接口运行。

下面的步骤可以在启动 Lumine2 前完成。当前配置应能发现 10 个工具。若客户端按需加载工具，记录实际可调用的工具，未显示总数可填“未知”。

1. `lumine2_status` 应返回 `active:false`、`held_inputs:[]`。本轮更新标识为 `movement_revision:"native-walk-v7"`。缺少 v7 时，在确认旧会话已停机后新开 Qoder 任务或重连 `uga-lumine2`，让 Qoder 重新启动 stdio 子进程。仅停止再启动游戏控制会话不会重新加载 Python 代码。服务已 ready 但 `mcp_list` 为空时，当前会话仍未挂载；不要启动游戏会话，报告情况后等下一轮重新发现工具。
2. `list_game_windows`：只列出当前可见的原神窗口，不激活窗口。
3. `inspect_follow_guide`：读取 `inexhaustible-rivers` 的 `river-blueprint-turn-survey`，可加 `reference_index:0` 验证本地参考图片。
4. 测试范围包含现场观察时，用 `select_game_target` 选择本次列出的窗口，再用 `observe_game` 查看 HUD 和游戏画面。多个窗口时核对目标，避免沿用旧窗口标识。

成功信号包括：Qoder 已载入 `uga-lumine2` 的工具列表；上述只读操作返回结果；参考图片至少能通过其中一种方式查看。Qoder 专用包装器保留原有 MCP `image/jpeg` 图像块，也在文本及 `structuredContent` 中给出图片类型和本地绝对路径，供模型未收到图像内容时回退。Qoder 官方 SDK 文档确认 SDK 工具结果支持 base64 图片块，但其 IDE/CLI MCP 页面未保证外部 stdio 图片一定进入模型上下文，因此这项仍需真实客户端实测。失败时记录 Qoder 是否展示图像块、本地路径是否可读，不要仅凭 OCR 文本执行移动。

## 实机接续与定位问题

1. 测试范围包含实机移动时，沿用同一条 MCP 连接，避免并行控制。`lumine2_status` 只反映当前服务进程的会话。确认本机 Lumine2 服务可用，调用 `start_lumine2`，参数为 `{"follow_guide":"inexhaustible-rivers","task":"不可使一切江河干涸，按现场地标分段验证寻路。"}`。记下 `run_dir`。启动会重置一次模型上下文，游戏可能获得焦点。
2. 用 `observe_game` 重新确认站位。最近的 Qoder 现场记录 `session-sz1kawa8` 在第 2 段 `river-upper-79m-start` 的 79 米高台：W 锁镜预览因镜头越界而被拒两次（v3 行为），共 `actions_sent=0`。纯转镜预览限幅至 120 像素，同样 `actions_sent=0`，随后确认松键并停止。该画面仅是历史定位，不能据此认定当前仍在高台。更早的第 9 段长梯位置也只供历史参考。
3. 仅在用户明确授权的测试中调用 `delegate_lumine2`。v7 精确方向示例 `{"follow_block":"river-upper-79m-start","objective":"只向右微步，遇断边或地面不明即停。","walk_keys":["D"],"exact_walk":true,"max_camera_delta":0,"max_walk_slices":1,"max_batches":1,"execute":false}` 只做预览，不能自动实发。`path_matches` 的历史路线文字保留给 DS，但不会混进此精确目标的 Lumine2 当前提示。省略 `execute` 默认为实发。
4. 若图片未内嵌，打开本次回执的 `local_image.path`。`kind=reference` 是攻略图。`kind=live` 需匹配当前 `capture_id`，会话内截图保存在 `run_dir/observations/`，会话前截图保存在 `artifacts/qwen4-quest-runs/mcp/observations-*/`。图片可能含 UID，外发前请遮盖。直接动作使用最新的一次性 `capture_id`，有效期最多 30 秒。过期时重新观察。
5. 分开记录模型提案、控制器拒绝和实际执行。`actions_rejected` 增加表示有提案被拦截。用 `actions_sent`、`inputs_released`、`progress`、`handoff_evidence` 和前后画面判断实发效果。遇到超时、取消或输入状态不明，先查状态和新画面，避免重复发出动作。若出现异常，在 `run_dir/lumine2-delegations/movement-*/` 找对应的 `delegation-summary.json` 与 `report.json`，记录目录名、批次和错误原文。
6. 结束时调用 `stop_lumine2` 停止自己启动的会话，核实 `inputs_released:true`，再查 `active:false`、`held_inputs:[]`。仅做只读检查时无需启动或停止会话。

## 核对步行预览

- `trim_walk` 默认关闭。显式开启时需同时指定精确方向、锁镜和步行片数。仅当六片完全符合指定方向、鼠标和滚轮全为零时，才可把长按缩短到本批上限。不会补键或改方向。若视觉地面检查否决全部授权方向且锁镜，v7 在推理前直接安全交接，`model_calls=0`、`handoff_evidence.phase="before_model"`；没有模型提案，也不算动作拒发。若模型提出不在 `walk_keys` 内的方向，v7 用 `walk_keys_mismatch` 在推理后安全交接；该方向不派发。连续空块仍按原规则交接。
- `observe_game` 在世界场景附加 `ground={risk_level,hazard,near_ground,foot_band,ground_occlusion_ratio}`。`near_ground` 描述较宽的相机近处条带；`foot_band` 是更贴近角色的一段。`clear` 仅为无启发式否决，不构成支撑面连续的真值；`unknown/gap` 不得步行。`S` 无后视条带，受限步行始终未知。v6 在整体风险 caution 且相似度不足 .60 时，将局部“clear”侧向带降为 unknown。v7 独立测量脚前高亮比例，超过阈值即将相邻地面标为 unknown，不依赖 floor_sim 是否进入 caution。历史帧回放覆盖这些规则，但不代表普适视觉准确率。
- 精确方向步行时，已匹配路线的方向提示由上层 DS 查看 `path_matches`，不会混进 Lumine2 当前动作提示；缺少有效参考图时也不注入路段方向回退文字。模型提议任何获准集合之外的方向都会以 `walk_keys_mismatch` 交接，且不会产生输入。
- `path_matches.reference_source` 标记 video/live。带 `next_video_reference` 时，它按当前攻略段中最早的唯一未来视频时间戳给出下一参考图，原始 `reference_index` 不保证单调。缺少、非法或重复时间戳时不推荐下一项；这仍只是路线证据，不是继续移动许可。
- `preview_actions` 只列新鲜并通过安全门的 `action_result`；原始值保留在 `native_proposals`，每条通过 `proposal_dispositions` 标记 `previewed`、`blocked`、`stale` 或 `not_dispatched`。不要把原始输出当作许可动作。
- 原生预览超出 6 秒时会在 `stale_previews` 标明帧龄。实发超过 6 秒仍丢弃。切换到该模式、更改方向或退出该模式时，SASH 可能重建上下文。首批宜预览，旧提案不会重放。若无步行/镜头权限，应检查是否由 v7 预先交接，避免重复请求模型。
- `native_proposals` 为原始输出，可能包含陈旧或被拒动作。`preview_actions` 只列 `action_result.ok=true` 且通过限制的新鲜预览；用 `proposal_dispositions` 区分 `previewed`、`blocked`、`stale`、`not_dispatched`。判断输入以 `actions_sent` 和执行回执为准，不以原始模型提案为准。

## 最新一轮现场反馈

Qoder 已在 `artifacts/qwen4-quest-runs/mcp/session-by_bzilq/` 完成 v4 验证，在 `session-jhrclo9t/` 完成 v5 验证，在 `session-_dam81rw/` 完成 v6 验证，并于 `session-rtlw43pc/` 完成 v7 验证。各轮 `stop_lumine2` 均回报 `inputs_released:true`、`release_error:null`，结束的 `lumine2_status` 为 `active:false`、`held_inputs:[]`。重要结果：

- 锁镜 W 预览 `movement-0neuf1bm` 在首帧 `near_ground.front=unknown` 时 `model_calls=0`、`actions_sent=0`，理由 `near_ground_unconfirmed`，攻略小地图定位同时保留（NCC 0.9255）。
- 首次纯转镜预览 `movement-x3tro4yf` 年龄 6.531 秒，正确记为 stale，不执行。第二次 `movement-ro6gbt1w` 帧龄 4.5 秒，镜头从提议 `[-65,175]` 限幅至 `[-45,120]`，`execute:false`。
- 单次纯转镜实发 `movement-5cgz4wkk`：仅发送相机，方向按键六槽全空；`actions_sent=1`、`actions_uncertain=0`、`inputs_released:true`，角色未移动，任务仍为 79 米。此证明的是受限相机输入与释放，不是步行安全。
- v5 对 D 的精确方向预览 `movement-32d7vu9f` 中，模型输出六片 A。该预览帧 6.547 秒，已超龄；地面检查只授权 D，输出 A 因左侧未知被拦截，`actions_sent=0`。但原始汇总仍把 A 列入 `preview_actions`。本次修复这两点：授权键不符即 `walk_keys_mismatch` 交接；预览列表只列通过安全门且新鲜的 `action_result`，原始提案另列并标状态。
- 同轮 W 预览 `movement-a3nn124t` 在推理前交接，`model_calls=0`、`actions_sent=0`，但相同环境的一张待机光效帧使侧向分数处在 0.55 附近。v6 将全局 `caution` 下侧向通过余量从 0.55 调为 0.60，并新增光效/无光效两帧与 ±5% 亮度回归。调整是保守启发式，不代表视觉准确率。需要下一次 Qoder v6 复测确认现场行为。
- v6 的 D 精确步行输出了六片 D，方向正确但超过单片限制；控制器将其缩短到一片。请求帧龄 6.953 秒，预览标记 `stale`、`preview_actions=[]`，没有实发。现场 `native_instructions` 不再包含攻略中“左侧草坡”提示，`path_matches` 仍包含该提示供 DS 查看。
- v6 的 W 预览在 `movement-oa7z7ymd` 推理前交接，`model_calls=0`，三向 near_ground 均 unknown。但复核同站位较早 D 帧时，整体 `floor_sim=0.496` 让风险落在 `safe`，即使脚前高亮比例约 44.9%，仍将右侧标成 clear。v7 将遮挡检查独立于 caution/floor_sim，并报告 `ground_occlusion_ratio`。
- v7 D/W 复测在 `movement-dw3vx7m2` 和 `movement-kavnf9hw` 均于推理前交接，`model_calls=0`、`actions_sent=0`，方向均为 unknown。两个现场帧的 `ground_occlusion_ratio` 分别为 0.135/0.123，低于遮挡阈值，所以 `hazard=uneven_floor`，不是 `ground_occluded`；当前帧没有 v6 记录中的绿色待机光效。现场仍安全停步，因而只验证不放行，没触发新增标签。
- 已脱 UID 的 v6 光效帧离线回放实测比例约 0.388–0.449；在原尺寸、864×486、1280×720以及 ±5% 亮度下，W/D 均在推理前被标 `ground_occluded`。这覆盖了现场本轮未重现的短时动画效果。
- 后续只读待机采样保存在 `artifacts/qwen4-quest-runs/mcp/observations-hcuh2t1v/`：7 次 `observe_game`、约 56 秒、间隔至少 3 秒、零游戏输入。确认动画实际出现后，两张光效帧 `3f5ec5d171ac467e9a40df2095663003.jpg` / `d3733c93ca6547a2bc4c55ac172a3827.jpg` 的回执比例为 0.473/0.465，均 `ground_occluded`、近地三向 unknown、脚边全 clear；前后无光效对照 `27d37639a929400bb49d65878ec411b4.jpg` / `8e6b6f2f4ac84aac9c75bb32f82e9ead.jpg` 为 0.142/0.144，均 `uneven_floor`。这解释了旧 D/W 帧未触发：其明亮待机光效并未出现。当前阈值（前景 V 高于参考地面中位数 80 以上的像素比例 >1/3）与光效/静止对照有清楚间隔，无需下调。
- 4 张脱 UID 的新观察帧现加入 `tests/fixtures/route_safety/`；离线回放复核标签、`before_model` D/W 交接、`model_calls=0`、`actions_sent=0`。Qoder 确认版本 `native-walk-v7`、`active=false`、`held_inputs=[]`，无正在进行的控制会话；收到结论后确认保持停机。

离线回放在 `tests/test_walk_replay.py` 使用已遮 UID 的高台原图、转镜后帧及 v5/v6/v7 待机光效/静止帧。它验证 before-model 交接、陈旧门、授权方向、预览状态分层、脚边/前方分开和独立遮挡否决；不代表模型实测或视觉安全真值。Qoder v7 的步行验证仅预览；本轮待机光效验证只有 `observe_game`，不含任何游戏输入。
- `native_proposals` 按批记录限幅前的 `request_id`、`kind`、`mouse`、`slots`，可与 SASH 的请求日志对照。`walk_adjustments` 和 `camera_adjustments` 记录调整。结合 `preview_actions`、`actions_previewed`、`actions_rejected` 和 `handoff` 判断提案是否通过。

## 回报给 UGA 维护者

请将以下信息反馈给维护者。可以直接回复，或在本次 `run_dir` 中新建 `qoder-feedback.md`，发回路径。没有执行的项目填“未测”。

```text
Qoder 版本、产品、指挥模型 =
MCP 连接、工具数、status 与 guide 结果 =
参考图与现场图各自的读取方式（内嵌 / 本地路径 / 失败） =
run_dir、起止路段、最后确认地标 =
预览批次、实发批次、拒发次数、位移与停步表现 =
首次异常 movement 目录、批次、工具参数、预期与实际、报错原文 =
前后画面路径、交接原因、权限提示或超时 =
结束时 inputs_released / active / held_inputs =
```

## 官方文档

- [Qoder 自定义 MCP 连接器](https://docs.qoder.com/zh/qoder/connectors)（页面标注发布日期 2026-08-24；取得于 2026-12-14）：桌面版自定义连接器、用户级设置文件和权限说明。
- [Qoder IDE MCP](https://docs.qoder.com/zh/user-guide/chat/model-context-protocol)（页面标注发布日期 2026-08-24；取得于 2026-12-14）：IDE 中添加 stdio MCP 服务、工具确认流程。
- [Qoder CLI MCP 参考](https://docs.qoder.com/zh/cli/mcp-reference)（页面标注发布日期 2026-07-28；取得于 2026-12-14）：stdio 字段 `command`、`args`、`cwd`、`timeout` 和协议版本。
- [Qoder SDK 工具返回](https://docs.qoder.com/zh/cli/sdk/tools)（页面标注发布日期 2026-05-20；取得于 2026-12-14）：SDK 的 MCP 图片 content block 格式；不等同于外部 stdio 截图展示保证。
