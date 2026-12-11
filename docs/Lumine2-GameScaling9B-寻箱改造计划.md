# Lumine2 + 本机 GameScaling-9B 分阶段移动与攻略跟跑计划

日期：2026-12-03（Asia/Shanghai）

## 目标与现状

按阶段完成“当前帧 → 本机 9B 选择 WASD/转镜动作 → Lumine2 执行短批次 → 新鲜帧复核”：(1) 大世界安全开阔区域连续自由移动；(2) 按已知位置接近宝箱并停车，不开箱；(3) 按 UGA 攻略跟跑找到对应地灵龛，到达后停车，不解锁/交互。当前已完成本机推理适配与安全动作白名单，并接通 UGA Win32 窗口采集；实机阶段移动行为仍需验证。当前是推理/评测，不是训练或微调。

本机 9B 指的是已存在的 `GameScaling-9B-S3.Q5_K_M.gguf` 与本机 llama.cpp OpenAI 兼容接口。此阶段是推理/评测，不是训练或微调权重；Lumine2 上游模型权重不在本机项目中，也不需要为此下载。

## 设计决定

1. **沿用原生 GameScaling 动作协议。** Lumine2 提供实时采集、200ms 六时隙动作编排、近期真实动作历史与停止/松键生命周期；GameScaling-9B 通过 `http://127.0.0.1:18081/v1` 返回原生动作块。暂不把它改造成另一种结构化方位 JSON，以免偏离模型训练协议。
2. **每一步都闭环。** 执行一批不超过 200ms 的动作后重新取新鲜帧；不使用固定寻路路线，不让第二个裁判替模型转向或移动。
3. **移动边界跨阶段一致。** 三种 GameScaling 任务模式（大世界自由移动、已知宝箱接近、攻略跟跑）都只放行 WASD 与有界相机 X/Y；屏蔽 F、其他键、鼠标按键和滚轮。只有已执行动作进入模型历史；不得记录或重放未执行提案。
4. **本机与有限预算。** 只允许 loopback 模型 URL；默认短历史适配现有 8192 context 配置，并设置有限步数。保留 Ctrl+F12/Ctrl+C、焦点检查、异常松键与输入回执，不因“放开模型决策”而移除这些系统安全闸。
5. **分阶段验收。** 先通过协议/停止/松键测试，再分别验收自由移动、已知宝箱接近、攻略跟跑。每阶段都验证真实输入回执和新鲜帧差异；到达宝箱或地灵龛必须依据独立可见地标/提示，不以模型自报成功为证。开箱、解锁、攻击、技能、菜单、冲刺和跳跃均不属于本任务。

## 实施顺序

- **P0（已实现）**：仅放行 WASD/有界相机 X/Y，滚轮归零；强制 `127.0.0.1`、历史最多两帧；阶段预算分别为自由移动 10、宝箱 15、攻略跟跑 60 次决策，连续 4 次空动作即停。GameScaling 每轮任务随当前图像放在 user message，系统消息只保留固定模式/安全/输出规则；自由移动规则压缩，空动作不进入自由移动/寻箱历史。仅在自由移动模式、模型六时隙均明确请求 WASD 时才允许末尾方向延续至多 2.5 秒；每 5ms 检查目标 HWND 前台状态，失焦立即松键退出；下一动作非移动、停止或预算耗尽均松键。新增 `--camera-only`，解析层直接去掉所有键盘键，只留模型相机动作；新增有界 `--temperature`/`GAMESCALING_TEMPERATURE` 调参（默认仍为 1.0），用于校准本地采样，不能视为训练。集成 UGA Win32 当前游戏窗口捕获。
- **P1（通过）**：全量测试 `42 passed, 3 skipped`，py_compile 通过；覆盖任务前置到 user message、空动作不入历史、全六时隙移动门槛、前台 HWND、失焦松键、2.5 秒延续边界、camera-only 剥离键盘、temperature 边界/传参。Win32 捕获多次取得当前游戏 `[1080,1920,3]` 新鲜帧，age `0–16ms`。
- **P2（首轮验收通过，迭代版限时尚未复测）**：简化提示的只读烟测输出六个 W；4 决策实机 pilot 中 **4/4 动作各六时隙均为 W**，四帧新鲜度 `0–141ms`，推理延迟 `1.90/1.93/1.92/3.52s`。前三块间接续方向约 `6.97s`，末轮推理超过延续窗口后自动松键；无模型外补发。首末画面显示角色从石桥移到前方草地/楼梯旁；凯亚任务距离 `12231m→12256m` 只作辅助佐证（非本路线距离）。之后将 handoff 轮询从 20ms 收紧到 5ms；硬边界单测通过，但此 5ms 版本未另做现场移动复测。记录：[4步实时轨迹](<../artifacts/oasis-model-search/lumine2-free-move-user-task-4step-2026-12-03-0732.jsonl>)；[开始画面](<../artifacts/oasis-model-search/free-movement-before-2026-12-03-0733.jpg>) / [结束画面](<../artifacts/oasis-model-search/free-movement-after-2026-12-03-0733.jpg>)。旧 20ms 轮询试验曾观察到约 14ms 超时延迟，故不把“精确墙钟上限已实机复验”混同于上述通过结论。本轮在桥头尝试 2 决策复测（`free_movement`、2500ms hold）时模型 2/2 输出空动作，因此没有新的现场持键/超时读数；记录：[5ms 复测尝试](<../artifacts/oasis-model-search/lumine2-free-move-5ms-cap-recheck-2step-2026-12-03-0913.jsonl>)。
- **P3（Lumine2/9B 已试，未通过，禁止宣称找到宝箱）**：将游戏地图定位到指南起点“特普洛绿洲·七天神像-冰”并传送；从安全桥头采得新鲜起帧。直接用“寻宝/找标记/转向身后”等自然指令多次得到六时隙空动作；于是添加 camera-only 防护，10 决策视野扫描中仅少数批次输出了小幅鼠标移动，键盘始终为空，仍未在画面中确认目标标记/宝箱。随后多次短步复测：默认温度下实时模型在桥头反复输出空动作；一轮 3 决策测试用六时隙 `W` 执行了 3 个动作批次，但后续屏幕仍未显示宝箱或可确认的路线进展，且近旁出现身份/危险状态不明的大型机械角色。`--temperature` 仅作有界采样调参：单帧离线对照在温度 0.2/0.5 有时给出 W，温度 0/1 给空动作；但实时低温运行再次输出空动作，精确实时帧的离线重放在 0.2/0.5 也出现空动作，故尚无稳定改进证据。为避免在无法判断大型机械角色时继续接近，停止移动；不按 F、不战斗、不打开、不拾取。最后再用简短 `W` 指令对 5ms 版本做一次 `free_movement` 单步实测（关闭 hold，模型仍空动作），随后温度 0.5 的 `chest_search` 单步也空动作；温度 0.5 在对应运行前的只读烟测曾给 W，但实机请求没有复现，表现仍不稳定。证据：[10步 camera-only 扫描](<../artifacts/oasis-model-search/lumine2-chest-camera-only-route-scan-10step-2026-12-03-0849.jsonl>)、[5步货箱扫描](<../artifacts/oasis-model-search/lumine2-chest-crate-scan-5step-2026-12-03-0850.jsonl>)、[最终5步向后扫描](<../artifacts/oasis-model-search/lumine2-chest-look-behind-final-5step-2026-12-03-0900.jsonl>)、[3步 W 输入记录](<../artifacts/oasis-model-search/lumine2-chest-approach-w-3step-2026-12-03-0859.jsonl>)、[最新 camera-only 复测](<../artifacts/oasis-model-search/lumine2-chest-temp05-camera-only-4step-2026-12-03-0927.jsonl>)、[低温实时空动作记录](<../artifacts/oasis-model-search/lumine2-chest-temp02-forward-1step-2026-12-03-0927.jsonl>)、[低温 W 实机未复现记录](<../artifacts/oasis-model-search/lumine2-chest-temp05-forward-1step-2026-12-03-0937.jsonl>)、[5ms 自由移动空动作复测](<../artifacts/oasis-model-search/lumine2-free-move-round4-one-short-step-2026-12-03-0937.jsonl>)、[最后新鲜帧](<../artifacts/oasis-model-search/lumine2-chest-round4-final-2026-12-03.jpg>)。旧 UGA 基线（非 Lumine2/9B）曾 5 次无交互抵达正确箱旁，摘要：[heldout 批测](<../artifacts/oasis-chests/batches/heldout-ovdh2_ax/summary.json>)；它不替代本阶段验收。指南：[宝箱路线](<../data/guides/oasis-rear-chest-dry.json>)。**须解决 9B 在寻箱指令下的反复空动作、确认箱/敌人定位并停车验证后，才可进入攻略跟跑阶段。**
- **P4（未开始）**：选 P28 的 `snezhnaya-shrine-02`；须先到攻略要求的焰羽谷西南传送锚点，再用 `guide_follow`。JSON 最后一块含“开启地灵龛”，运行前必须移除，仅到门前停车；绝不解锁/交互。当前尚未完成 P3，故本阶段不启动。路线：[地灵龛指南](<../data/guides/snezhnaya-shrine-02.json>)。

## 停止条件

端点非本机、模型输出不完整/不合法、屏幕采集非当前游戏或帧过期、目标窗口失焦、输入回执失败、连续无进展、预算耗尽、区域/地形风险不明，均须释放输入并停止。任何一次搜索都不得重放旧提案或把模型自报“已找到”作为成功证据。

## 本机 Gateway 替换模型试验（2026-12-03 11:29–12:35，Asia/Shanghai）

本轮将 Lumine2/GameScaling 客户端环境变量指向 `http://127.0.0.1:3425/v1`，模型为 `group/deepseek-v4.1-flash-1017`（Magpie 本机网关目录中唯一列出的视觉模型）；没有改权重或训练模型。网关目录确认模型接受图像输入；Win32 捕获到 `[1080,1920,3]` 新鲜帧，age `16ms`。第一次一决策移动尝试因为游戏失焦而中断，6 个 W 没有执行；随后重新聚焦后，一批 200ms 的六时隙 W 成功执行并立即松键，推理 `4.49s`、动作 overrun `3.7ms`。再做 3 决策连续移动，三批均为六时隙 W 并已执行，帧序号 `1/32/44`，帧 age `16/78/125ms`，推理 `6.29/2.38/2.14s`，动作 overrun `2.9/0/3.3ms`；画面角色从桥面往前推进到绿洲道路。该 3 批短 pilot 证明网关模型可进行连续短程移动，但不等同长程自由移动验收。记录：[首次焦点中断](<../artifacts/oasis-model-search/gateway-free-move-20261203-112910.jsonl>)、[一批短移](<../artifacts/oasis-model-search/gateway-free-move-20261203-114848.jsonl>)、[三批连续短移](<../artifacts/oasis-model-search/gateway-free-move-20261203-122118.jsonl>)。

寻箱方面，Lumine2 对当前帧的一步胸箱探测（预算 1）返回六组空动作并立即停，未前进、未交互：[空动作探测](<../artifacts/oasis-model-search/gateway-chest-probe-20261203-115440.jsonl>)。camera-only 扫描再次表明网关的若干响应不符合 Lumine2 原生 6 组动作格式，解析失败后均丢弃、没有派发动作：[格式错误扫描](<../artifacts/oasis-model-search/gateway-chest-camera-only-20261203-122630.jsonl>)。

同一轮误以为所在区域不属于绿洲；后续参考定位器对采集帧取得高置信度匹配（confidence `0.978–0.992`），但 UGA 标定起点偏差为约 `8.3,-11.3px`，超过直接运行的 `3.2px` 门槛。只读看游戏地图画面可确认显示“特普洛绿洲”。尝试使用已有 Oasis map-reset 脚本进行复位时，现行地形锚点判据未通过（`map mismatch: scale-aware oasis terrain`），无点击传送、无地图重定向完成；不应把地图旧模板/当前缩放条件不满足误当作不在绿洲，也不能绕过失败守卫强行传送。复位证据：[reset receipt](<../artifacts/oasis-model-search/gateway-oasis-reset-64gw4weo/reset.json>)、[当时地图帧](<../artifacts/oasis-model-search/gateway-oasis-reset-64gw4weo/map.jpg>)。

随后运行 UGA 的结构化导航接口接网关。只读预览得到合法 JSON 动作，但普通提示下以 `approach=not_found`、置信度 `0.25` 建议前进；已知路线提示下建议航向变化，但独立白色宝箱标不在中心，故 motion gate 按设计拒绝 W。受限实机尝试限定 20 决策/150 秒/最多 5 秒 W，要求标记中心且路径清楚后才能走；模型实际派发了 12 次 camera-only 转动、W 时长 `0ms`，未定位标记至中心、未见箱体或正确提示，亦未打开/交互。第 13 次模型置信度跌至 0.2 时，实验适配器的终止动作对象构造不符合 runner 白名单，触发 `unknown_or_modified_primitive` 并安全停止；日志证明所有动作后均无按键持续（`held=[]`），但需将该适配器问题与模型路线是否有效区分。完整日志：[UGA 受限实机尝试](<../artifacts/oasis-model-search/gateway-known-chest-live-ax24nx1t/trace.jsonl>)、[摘要](<../artifacts/oasis-model-search/gateway-known-chest-live-ax24nx1t/report.json>)、[前帧](<../artifacts/oasis-model-search/gateway-known-chest-live-ax24nx1t/frame-001.png>)、[末帧](<../artifacts/oasis-model-search/gateway-known-chest-live-ax24nx1t/frame-013.png>)。此外，`scripts/oasis_model_search.py` 的原始动作臂在网关上未成功形成一个可执行的有效提案（一次单步预览以 `gamescaling_invalid_action` 结束）：[无效动作预览](<../artifacts/oasis-model-search/random-view-1oirclu9/trial-1/trace.jsonl>)。



## 地图校准的离线修复（2026-12-03 13:11，Asia/Shanghai）

旧窄海岸条已替换为已成功传送截图中的完整绿洲地图视野参考；只拟合相似变换，要求互检特征点覆盖率 ≥0.06、内点 ≥120、内点比例 ≥0.55、地图内点横纵跨度分别达到参考尺寸的 20%、旋转 ≤1.5°、缩放 0.50–3.50、残差中位数 ≤0.8px。点击点通过同一仿射变换映射，不再按“模板原点+手调缩放偏移”计算。后续仍有独立的叠加选项、面板、地区文字、传送按钮与新鲜落点校验；任何一项不符都失败关闭。参考截图和量测点元数据：[地图参考](<../data/ui/oasis-chests/oasis-map-reference.png>)、[参考元数据](<../data/ui/oasis-chests/oasis-map-reference.json>)。

离线回归已覆盖一次成功 1.0×地图、当前 2.394×/2.563×缩放地图、1280×720下采样，以及枫丹其他地图负样本和随机纹理；3 个校准测试与寻箱搜索回归共 83 项通过。仿射点预测与保存画面中的已知选点分别相差不超过 4px。此结论仅说明配准/拒绝逻辑通过历史截图回归；**修复版尚未在游戏内执行复位**，不代表网关模型已找到宝箱或 Stage 2 已通过。当前最新起始帧参考定位偏移约 `[8.29,-11.25]px`、confidence `0.992`，可确认在校准区旅行范围内但未达到直跑起点 `3.2px` 阈值；将只通过上述受保护复位过程调整，不能绕过。最新预检画面：[当前起始帧](<../artifacts/oasis-model-search/stage2-oasis-preflight-1309.png>)。
