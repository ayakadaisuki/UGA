# 模型可调用的共享本地知识库

## 指挥模型（大模型）

`uga.executor.tool_schemas()` 把只读函数 `uga_kb_search` 暴露给 OpenAI-compatible `tools` 模型；跨 harness MCP 也提供同名工具。模型可按需查询：

```json
{"query":"黄灯小门 第一段长梯","scope":"guide","limit":4,"route_hint":"river-blueprint-stairs"}
```

`scope` 可为 `all`、`guide`、`mechanics` 或 `pitfalls`，每次最多返回 6 条及有界摘要。`route_hint` 用来优先对齐当前跟跑路段。工具不截图、不调用模型、不操作游戏。检索结果只有条目编号、证据等级与摘要，不向模型暴露归档文件路径。

## 原生 Lumine2（小模型）

控制器只在未指定 `walk_keys` 的普通委派开始时，用短目标和当前攻略路段 ID 检索同一知识库。指定受限 `walk_keys` 后跳过自动检索，以免知识材料抢占关键硬限制上下文；该轮只附当前局部目标、当前画面证据和动态安全限制。`lumine2_native_movement` 使用原生 `action_only`，由控制器代查。普通委派每轮在 2048 字符以内追加一条最多 320 字符的参考，保持 SASH 的 system prompt 不变。无匹配或空间不足时跳过追加。已附上的命中 ID 记入 agent 报告及委派摘要。

共享索引包括视频/路线阶段、机制卡、验证过的避坑记录与跟跑路段。回答必须将这些历史资料视为参考：先检查当前游戏画面、任务 HUD、当前阶段和安全守卫；指南参考图、检索结果或“已执行”均不证明角色到达、解谜成功或任务完成。只有游戏内明确证据才可确认进度。

`tests.test_lumine2_native_adapter` 对比 MCP 查询与同路段 Lumine2 请求中的命中编号及实际文本。`tests.test_agent.VisualNavigationTests.test_readonly_knowledge_reaches_director_history_without_input` 验证大模型查询回执可读且不会发送游戏输入。
