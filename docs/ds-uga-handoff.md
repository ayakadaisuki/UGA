# DS 指挥 UGA 的测试交接

## 可直接交给 DS 的指令

> 你是 UGA 的上层路线指挥器。先用 `lumine2_status` 确认 `movement_revision:"native-walk-v7"`、目标窗口、没有其它会话且 `held_inputs:[]`。每批 `delegate_lumine2` 只给一个局部目标和明确停止点，必须填写本批方向、镜头上限、片数、`follow_block`；先 `execute:false` 预览。省略 `execute` 默认为实发。完整攻略方向由你核对；当 `exact_walk:true`，Lumine2 不接收参考图的行进方向提示，只按局部目标和授权键行动。定位攻略地标和判断当下地面是两件事：路线参考与小地图匹配都不能证明落脚面连续。检查每次 `observation.ground`、`ground_checks`、`path_matches`、`native_proposals`、`proposal_dispositions`、`preview_actions`、实际输入、前后画面和松键。raw proposal 不是许可动作；只有状态为 `previewed` 的新鲜、通过约束提案才能作为可执行预览。若 `handoff_evidence.phase:"before_model"`，这是控制器在推理前安全停机，不要原样重试锁镜动作。需看路线时另开纯转镜批次；实发前必须根据新鲜现场重新确认方向和范围。出现不确定情况立即停步。结束时停止本次会话并确认松键。

## 从停止状态接手

1. 先查 `lumine2_status`，必须为 `movement_revision:"native-walk-v7"`。有未松开的输入或非预期活跃会话时先核实，避免多个控制器同时操作。若旧版本，先确认会话停止，再新开/重载 UGA MCP 连接；仅重启游戏控制会话不会重载 Python 代码。重载后 `target` 可能为空，调用 `list_game_windows` 后用当前窗口标识调用 `select_game_target`。
2. 已获准实机测试时，用 `start_lumine2` 绑定 `{"follow_guide":"inexhaustible-rivers","task":"不可使一切江河干涸，逐段核对地标，路不清时停步。"}`。启动会重置一次模型上下文，后续沿用同一会话。游戏控制需要前台，默认允许一次聚焦。
3. 确认 `active:true`、`held_inputs:[]`。用 `observe_game` 核实画面、血量、任务和站位。用 `inspect_follow_guide` 对照当前路段。攻略图只用于辨认地标。
4. **历史位置不是当前站位。** 最近一次 Qoder 只读/预览测试在第 2 段 `river-upper-79m-start`、任务距离约 79 米的高台；高台画面标出左侧草坡、脚边石板及右侧断木/临空。该会话已停机。启动后必须重新观察并核对阶段、角色、血量和地面，不能据此自动恢复或执行移动。

## 受限步行预览

先观察当前现场。若仍在上述高台，不要把历史攻略中的左右方位硬套到实景。只有可见近处连续落脚面、目标方向与授权键一致时，才提出步行预览；否则先停步或单独观察。下面示例仅为受限预览，不代表高台已安全可走：

```json
{"objective":"向左前方微调到第一段长石梯中线，抵达梯脚即停。","max_batches":1,"execute":false,"follow_block":"river-blueprint-stairs","walk_keys":["W","A"],"exact_walk":true,"max_camera_delta":0,"max_walk_slices":2}
```

`execute:false` 会调用模型、占用上下文，也可能使游戏获得焦点。它不发送游戏动作。先核对 `preview_actions`、`actions_rejected`、`handoff_evidence` 和返回画面。`execute:true` 会重新推理，提案可能变化，不能执行旧预览。省略 `execute` 默认为实发。

- `walk_keys` 限定允许的方向键。`[]` 只允许转镜或空闲。省略该字段会进入普通委派。
- `exact_walk:true` 要求所有非空片同时按下指定键，允许单方向或一组斜向双键。上例只允许 W+A 或空闲。
- `max_walk_slices` 取 1 到 6，要求 `walk_keys` 非空。每批有六个约 33 毫秒的时间片，斜走算一片。上例最多按方向键约 66 毫秒。默认步行片数超限时整批拒发。可选的 `trim_walk:true` 仅适用于精确方向、锁镜和明确步行片数的原生委派，仅截短六片完全同向且无鼠标输入的长按。[预览和回执说明](qoder-uga-handoff.md#核对步行预览)列出适用条件与冷启动行为。
- `max_camera_delta` 要与 `walk_keys` 一起用，每轴 0 到 400 像素。0 锁镜头。单独观察转角时可用 `walk_keys:[]` 并给出正的镜头上限，移除 `exact_walk` 和 `max_walk_slices`。
- `observation.ground` 报告 `risk_level`、`hazard`、`near_ground`、`foot_band` 和 `ground_occlusion_ratio`。`front/left/right` 是较宽的近处地带；`foot_band` 只描述更靠近脚边的一段。脚边 `clear` 不代表脚边到前方连续；`near_ground.clear` 也仅表示当前图像启发式没有发现否决证据，不是安全证明。`unknown` 不得当成 `clear`。后方 `S` 没有图像条带，受限步行中按 `unknown` 处理。
- v6 在全场地面为 `caution`、侧向相似度又低于 0.60 时，把本来没有局部断层提示的一侧降为 `unknown`。v7 另行检测脚前高亮遮挡：前景 V 高于参考地面中位数 80 以上的像素比例超过 1/3 时，即使整体相似度误判为 `safe`，也会将受遮挡的近地条带标为 `unknown`。Qoder 只读现场对照验证了实际绿色待机光效（ratio .465–.473）会标 `ground_occluded`，消退后静止帧（.142–.144）不会；不应为旧的无光效帧下调阈值。两者都是保守启发式，不代表概率，也不取代画面复核。
- 精确方向步行时，路线提示仍通过 `path_matches` 返回给 DS，但不再拼入 Lumine2 当前动作文本；缺失/无效参考图时也不会把路段方向文字拼入精确指令。模型若提议获准集合之外的任何方向，`handoff_evidence.reason="walk_keys_mismatch"`，无输入。
- 只有 `action_result.ok=true` 且 `preview=true` 的动作才出现在 `preview_actions`。陈旧或被安全门拦截的动作仍保留于 `native_proposals`，并在 `proposal_dispositions` 标为 `stale`、`blocked` 或其他非许可状态。
- 当所有获准方向被地面/悬崖否决且镜头锁定时，v7 在调用 Lumine2 前交接：`handoff_evidence.phase="before_model"`、`model_calls=0`。这不等于模型拒发，也不等于发出过游戏动作。不要原样重复锁镜委派；若现场可视且需要检查衔接，另开 `walk_keys:[]`、正向 `max_camera_delta` 的纯转镜预览。

## 每批回执

| 读到的信号 | DS 下一步 |
| --- | --- |
| `inputs_released` 未确认或 `actions_uncertain` 非零 | 停止追加输入，核实控制器状态和松键结果。 |
| `progress=moved` | 结合 `translation_evidence`、`observation` 和地标检查移动方向。位移本身无法证明方向正确。 |
| `progress=walk_sent_unverified` | 已发送步行，位移仍待确认。检查是否贴墙、碰到门框或视角偏离，避免重复同一长动作。 |
| `actions_rejected` 非零 | 查 `rejections` 和 `walk_limits`。同次委派中较早的批次可能已经执行。 |
| `handoff=true` | 看 `handoff_evidence.reason` 和新画面。用 `path_matches` 的 `phase`、`timestamp` 核对位置。参考图编号不代表行进顺序。 |
| `path_matches.next_video_reference` | 这是同一攻略段内按有效视频时间戳找到的下一个唯一地标，不是本批动作。参考图编号可能前后跳动；没有时间戳、时间戳非法或重复时不会给出自动下一项。 |
| `phase=before_model` 且 `model_calls=0` | 控制器在推理前交接；没有 Lumine2 提案或游戏输入。重新观察/规划，不要原样重试。 |
| `proposal_dispositions` 显示 `blocked` 或 `stale` | 该 raw proposal 不是有效预览。只依据 `preview_actions` 中与之对应的已验证项决定下一步。 |
| `near_ground` 有 `unknown` / `gap` | 不要据小地图高匹配或脚边 `clear` 推断可通行。对应方向停步；视野允许时单独纯转镜重新观察。 |

`path_matches.reference_source` 区分视频图与静态现场参考。`next_video_reference` 只提供下一地标提示，不自动推进任务。视频时间戳接受 `mm:ss` 或 `hh:mm:ss`，秒字段小于 60，三段格式的分钟字段也小于 60。`arrival_candidate` 提醒核对终点，`video_backtrack` 提醒检查是否走回头路，`heading_diverged` 提醒检查朝向。连续证据只在同一次委派内累计，单批委派需要 DS 自行对照前后画面。台阶光效被识别为 `stair_glare` 时，受限步行每批最多两片，保留更严的用户设置。检测到断崖会阻止步行。

## 第 10 段现场确认

`river-blueprint-turn-survey` 沿可见长梯到转角平台先停。实发委派需指定 `walk_keys`。直接动作仅允许 `walk`、`look`、`turn`、`wait`，需携带最新、一次性且有效期 30 秒的 `capture_id` 和当前 `follow_block`。人工核实第二段阶梯与上层通道连通后再推进。实测开始前先以 `execute:false` 预览，不以离线测试替代现场确认。

委派回执中的 `success_verified` 固定为 `false`。完整任务的验收需要同一张新鲜画面同时显示“不可使一切江河干涸”和绿色“任务完成”。测试结束时调用 `stop_lumine2`，确认 `inputs_released:true`，再查 `lumine2_status` 为 `active:false`、`held_inputs:[]`。

## MCP 连接

如果宿主已经保持旧 MCP 连接，需要重启或重载该 UGA MCP server 后才能看到 `exact_walk`、`max_camera_delta` 和 `max_walk_slices`。可先在独立 stdio 进程执行 `tools/list`，确认 schema 已包含这三个字段。配置生成和冷启动检查见 [`docs/mcp-setup.md`](mcp-setup.md)。
