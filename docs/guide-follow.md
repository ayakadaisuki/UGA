# UGA 视觉攻略跟跑

`python -m uga follow` 默认只显示攻略；即使看的是游戏窗口，没有 `--execute` 也不会输入。每次实机关联一个当前游戏 PID/HWND，不按标题模糊寻找目标。默认不抢前台；失焦、F8、无法确认松键都终止。程序只看客户区画面，不读游戏内存。

```powershell
.\.venv\Scripts\python.exe -m uga follow --preflight
.\.venv\Scripts\python.exe -m uga follow --guide guides/follow/grinn-npc-short.json
# 在已有图片上做一次模型观察。IMAGE 替换为要看的现有本地图片。
.\.venv\Scripts\python.exe -m uga follow --start river-first-mirror --image IMAGE
# 真实试验：先用 windows 核实当前前台游戏引用，把 REF 换成 PID:0xHWND。
.\.venv\Scripts\python.exe -m uga windows
.\.venv\Scripts\python.exe -m uga follow --target REF --execute --backend servo --start river-first-mirror --through river-first-beam --seconds 150 --max-steps 40
```

## 信号如何流动

1. [攻略加载器](<../uga/follow_guide.py>) 复用现有 v1 格式，并按块附上参考照片、参考图内 ROI、允许的动作与验收条件。参考图的屏幕坐标**不**是游戏的当前坐标。摄像机角度不同或路线缺参照时，不按视频时间盲跑。
2. [单步视觉模型](<../uga/follow_brain.py>) 取有标识的当前帧、可选的上次动作前帧、至多一份攻略参照和两张本帧无标记局部；输出一个绑定当前帧的建议。把输入前后帧、目标点、可走地面和动作回执连起来检查，不能以物体名或模型自述代替指认。
3. [运行器](<../uga/follow.py>) 在动作前复抓现场；角色或镜头已变则弃发。`direct` 跑原有定时动作；`lumine2` 只收一个受限移动块；`servo` 由[本地控制器](<../uga/follow_motor.py>) 在持键期间独立跟踪目标，看到提示、跟丢、超时或失焦时尽快松开。时长不等于步速。可用普通移动和有界按住 Shift 的冲刺；未配置能复位的真正步行适配器时，拒绝切成步行，不偷偷用常速冒充步行。
4. [视觉验收](<../uga/follow_witness.py>) 将物件、同一行的 F 与指定文字、机关退出键帽、折射线和任务名+绿色完成分别测量。跟宠、任务菱标、地图位移、其他 F 提示、已有亮线都不是本次交互结果。单次 F 无后验结果时不会重复；复现首镜时先核前置、按攻略短移解除待机、再核提示，才发送 F。光口几何仅是导航候选；近距离身份另需金属支座特征，不能因画出光线直接授权 F。

每次运行创建独立目录，含 `report.json`、逐行事件与动作前后截图；`through_block_verified` 只是指定块通过，**不是任务完成**。`success_verified` 只在当前画面同时出现目标任务标题和绿色完成徽记后置真。继续关卡前请看新的后图，尤其不要拆除已经放对的复制镜。

## 模型与对照

`uga follow` 未指定 `--config` 时默认使用[本机 Qwen4 配置](<../configs/qwen4-follow-local.json>)、`servo` 与异步感知；即使本机模型离线也不切回 3425。显式提供 `--config` 且不启用异步时可进行串行对照。不需要运行 Lumine2。固定测试入口为 `python scripts/run_uga_qwen4.py`；`--preflight` 会区分权重是否真正加载，但不会冒充视觉测试。详见[切换交接与实测](<../UGA-交接-Qwen4本地推理与异步跟跑-20261210.md>)。`--async-perception` 保留后台感知；模型不可用时报告失败，不去借用其他服务。历史 3425 对照必须显式提供[旧路由配置](<../configs/follow-3425-legacy.json>)；旧 `--backend lumine2` 仅供主动选择，不能让已停止的模型自动恢复。`--require-start-image` 可比较相机/位置是否复位，不能代替同模型、同攻略、同画面的对照。

## 从上层复制镜往后

建造用 `--build-permit` 绑定单一攻略块、可用数量、合法预览和承托面，现场复拍后仅原位单击一次；改注释或重排 JSON 不会让同一块重新可点。二维光线与物件的重合只是调整意见，不证明拦光、不能代替后图。只有当前场景内的指定晶心以及新响应才能验收本次射窗。大块前景蓝晶会遮住实际接收点；若攻略含实测 `aim_calibration`，模型可选择画面上真正可见的建筑锚点，提出 `align_camera` 的 `registered_receiver` 工具。它不假装隔着遮挡看到了晶体。只有双图样重新配准且误差有进展才准下一次短调，不能用计算出的坐标宣布命中。

`--takeoff-permit` 是单个 `launch-visible-glide` 块的可选执行器，不能与建造许可混用。配置 `schema: uga.takeoff/v1`、`block`、`review`、`image`、相互独立的归一 `ledge` / `landing` / `ground_control` 框及 `flight_hud` 三份图样（`person` / `space` / `climb_x`）。模型必须在**当前可达落脚面**内选点。两次地面检查 → 一次起跳 → 视觉确认离地后才展开翼 → 两帧部署 HUD 后仅朝重新认出的落脚面短移；爬墙/目标丢失/失焦即停。翼收回或监测结束都**不算到达**。飞行块独立验收两张新帧的目的地石面（`arrival` 或 `arrival-object`）、脚与石面接触（`landing-contact`）、匹配且未变暗的普通操作区（`ground-control`）；缺少任一项不推进。截至当前只用实拍素材和模拟输入做过这段的回归，未将录像航线标成本次实机飞行。[实现](<../uga/follow_takeoff.py>)和[实机断点](<../UGA-实机进度-攻略跟跑-20261210.md>)。

战斗不在正在发键的跟跑进程里启动。该进程记录交接意图、原始帧和哈希并退出；[父进程接口及示例](<../uga/follow_bgi_live.py#L24-L62>)实际验证子进程已退出、窗口和前台、敌人及左侧战斗任务。只有这些独立证据同时成立才准启动既有 BetterGI 一次；自然结束后重新采样并验世界 HUD，所有权未知时不重试。请勿用演示 ROI 或旧时间戳伪造现场证明。

详见[原规划](<../UGA-规划-攻略跟跑与大模型直控-20261210.md>)、[攻略格式与格林例子](<follow-guide-format.md>)、[首镜本次记录](<../artifacts/follow-validation-20261210/first-device/follow-719knmeo/report.json>)与[本地 Basalt 真实图像对照](<../artifacts/qwen4-basalt-handoff-20261210/run-zcuw0oc0/vision-controls-final.json>)（[启动前历史诊断](<../artifacts/follow-validation-20261210/qwen-diagnostics/report.json>)只描述当时）。
