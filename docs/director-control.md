# API 指挥与游戏控制：运行约定

本文件覆盖旧监督模式、先前单模型自主试验，以及本轮恢复任务使用的 NewAPI 主控与 Lumine2 移动委托模式。具体运行模式、凭据来源和可用工具以各自脚本与运行回执为准。

## 本轮运行路线：NewAPI 主控 + Lumine2 高频移动

- 实机入口：[scripts/director_newapi_lumine2.py](../scripts/director_newapi_lumine2.py)，授权记录与输出位于 `artifacts/director-20261208/newapi-lumine2-controller/`。
- 主控从 `.private/director.json` 读取 Windows DPAPI CurrentUser 加密凭据；不把密钥写入脚本、授权文件、日志或环境变量。NewAPI `/models` 已返回 HTTP 200，当前唯一列出的模型为 `deepseek-v4.1-flash-1017`。
- 同一模型以两种职责运行：主控使用 UGA 工具调用，可直接选择游戏内移动、镜头、交互、战斗、菜单和谜题工具；`uga_lumine2_move` 把一个短途标点和停止条件交给 Lumine2 动作协议。Lumine2 每次根据新鲜画面输出六时隙动作，限 WASD、Space 与镜头，其他游戏决策返回主控。
- 主控与 Lumine2 对每次实际输入都短暂取得同一个 BetterGI 输入租约，并重新检查 BGI 停止边界与窗口焦点；每批输入结束后松开并重新采帧。凭据不转发给本地 Basalt。
- 原 `192.168.2.19:8090` Basalt 兼容代理目前不可连接，因此本轮不启动该代理。`api.ayaka.uno` 模型清单只有一个可用 ID，故主控和 Lumine2 暂时共用该模型 ID；角色提示和 Lumine2 原生动作解析分开。这个路线的实际导航能力须以本轮回执和画面为准。

## 分工

- API 指挥模型读取当前截图与临时知识库，提出一个有界动作及可观察的停止条件。
- Lumine2 只负责一个短目标的移动与镜头，每轮最多 40 批，默认禁止跳跃。完整动作批次由允许列表校验，拒绝攻击、技能、菜单、地图和交互。
- API 也可以建议 `direct`：1–3 个短步、转镜或前跳原语。主代理审查后由原生后端执行，每个原语不超过 1 秒。
- 战斗只交给现有 BGI 监督器。启动只发送一次 `0`；等待 BGI 自然结束，禁止第二次 `0`。未知状态阻止后续输入。
- 传送与交互只调用本地登记、经核实且绑定脚本哈希的外部后端。没有登记的目的地即不可用，不能改用模型点地图。

## 监督模式的本地视觉模型（旧默认路径）

旧监督流程默认配置为 `.private/director-local.json`，指向用户指定的 OpenAI 兼容视觉端点 `http://192.168.2.19:8090/v1`，模型 ID 为 `Qwen4-35B-A3B-OBLITERATED`；该本地端点不需要 API key，配置以空 `api_key_dpapi` 表示无认证，不发送 Authorization 头。此前的 `.private/director.json` 和其中 Windows DPAPI CurrentUser 加密的远端凭据保留原样；旧监督流程不加载或转发它们。本轮 NewAPI 自主流程按上方说明显式加载远端配置。模型 ID 来自服务 `/v1/models`，不证明实际厂商或架构。

该 OpenAI 兼容端点用于 Director 的截图识别/有界规划；它不是 Lumine2 原生实时 motor server（其 `/health`、`/reset`、动作协议及调度接口不同）。导航执行继续由独立 Lumine2 movement-only worker 完成，不会把该端点的普通 JSON/文字输出直接当键鼠动作。端点繁忙或拒绝请求时，规划失败并且不发送输入；不得回退到远端旧模型。截图只发送到上面明确配置的局域网端点。

旧远端 API 曾通过两轮随机图像探针，但该结果不适用于新本地模型。2026-12-08本地模型单张合成视觉探针通过（六字符转写、左右颜色均正确，1次请求、约6.6秒）；随后对新鲜原神截图的只读提案也成功（`observe`、1次请求、约13.7秒、`input_sent=false`）。这只验证固定合成图与当前单张画面的部分文字/对象读取，不证明导航能力、效率优势或谜题完成。Lumine2原生motor服务仍未验证：本轮客户端解析出的默认地址是 `localhost:8000/v1/chat/completions`，其 `/health` GET 返回HTTP 400，WSL内没有对应监听；通用Basalt/OpenAI端点8090的健康字段也不满足Lumine2要求，且不得直接将其作为motor。

先前的用户授权单模型自主试验使用本地 Qwen 从每张新截图选择游戏动作，主代理事后监控和保存证据。该历史模式仅对 `scripts/director_user_autonomous_step.py` 的有效授权记录生效；本轮使用本文件顶部记录的 NewAPI 主控与 Lumine2 委托路线。两种模式都绑定授权 PID/HWND、核对 BGI 停止边界并在每次推理前释放输入；没有终态输入证据就保留全局 ownership 阻断。模型没有自动成功证明，任务进度须由主代理查看实际目标画面与回执确认。旧的 `uga.director propose/approve/execute` 流程仍按下文保留的监督模式运行。

## 单模型自主执行

用户授权记录绑定当前游戏 PID/HWND、本地视觉模型、目标攻略范围、运行目录、最长运行时间与决策预算；授权内容哈希写入每轮会话记录。一次授权只能启动一次，不存在按提案生成或伪造 lead 审批的步骤。执行器采用 `uga.agent` 的闭环：本地模型看当前截图并选一个工具，工具执行后释放输入，再采集新截图交给同一个模型。游戏动作包括移动、镜头、跳跃、交互、按键宏、鼠标点击/拖动/滚轮及地图界面操作；OS快捷键被拒绝，输入只发送到绑定的前台游戏窗口。

实机命令入口为：

```powershell
& './.venv/Scripts/python.exe' -B scripts/director_user_autonomous_step.py
```

脚本在开始输入前写入授权消费记录与 ownership marker，在整个会话期间占用 BetterGI 共享控制租约，并在每次工具动作前核对 stopped-log 边界。 `report.json` 保存逐轮模型调用、工具收据与停止原因；`monitor.jsonl` 记录实时进度。模型声明完成仍标记 `success_verified=false`，由主代理查看实际目标画面后报告进度。

## 一轮监督执行

在项目根目录运行，下方 `$py` 指已安装游戏依赖的 Python。PID/HWND 必须来自当轮实际观察，示例数字不能沿用到新游戏进程。

```powershell
$py = '.\third_party\Lumine2\client\.venv\Scripts\python.exe'
& $py -B -m uga.director capture --pid <observed-pid> --hwnd <observed-hwnd> --out '<new-directory>\current.png' --focus
& $py -B -m uga.director propose --observation '<new-directory>\current.observation.json' --task '<one short objective>' --out '<new-proposal-directory>'
```

`capture --focus` 是主代理显式恢复游戏焦点的入口，不是 API 能力。模型执行阶段不自动夺回焦点；焦点丢失会释放本轮输入并终止。

主代理必须实际读取截图、建议、预期结果和查到的知识；如果建议与画面不符，丢弃建议，重新观察。审查通过后：

```powershell
& $py -B -m uga.director approve '<proposal-directory>\proposal.json' --review '<what the main agent independently verified>'
& $py -B -m uga.director execute '<proposal-directory>\proposal.json'
```

普通截图最多保留 90 秒有效期，审批有效期 30 秒。战斗审批要求被审查截图不超过 20 秒，执行时不超过 25 秒；战斗请求保留原截图的真实时间与哈希，不把新截图冒充已审查证据。过期就重新观察和规划。

每个 `proposal_id` 全局只能消费一次，复制目录也不能重放。父编排器在等待 Lumine2、BGI 或外部脚本时不持游戏输入租约；工作进程持同一共享租约。Windows venv Python 启动器可能产生真正的控制器子进程，父进程在运行期间记录真实后代关系，并核验已观察到的进程全部退出。motor 还必须有匹配目标及已观察控制器 PID 的 `cleanup_completed=true` 和 `inputs_released=true` 终结回执。BGI 停止核验覆盖日志身份、停止边界及跨日新日志，不能仅凭进程退出认定已停止。

外部动作由 `uga.director_external` 在同一租约内执行已校验的同一份脚本字节；登记脚本导出 `run(context)`，不接受模型传入代码或任意参数。当前只登记 `context-f`：仅在主代理确认屏幕有明确 F 提示后，单次 F 0.08 秒并等待 0.7 秒。尚无可用于本任务的登记传送目的地。外部动作需真实退出、终结/接受/释放回执、登记哈希及目标身份全部匹配，随后重新截图。

## 证据与未知状态

建议目录保留当前截图引用、模型决策、公开模型路由（仅base_url/model，不含凭据）、API 用量/延迟、检索条目、独立审查、全局消费记录、工作进程与执行回执。原生短动作另有前后截图及输入释放记录。API 协议失败会保存 `proposal-failure.json` 与已供给知识，明确 `input_sent=false`、不自动重试。诊断仅保留固定白名单错误代码及字段；未知错误用 `unclassified/decision`，不记录原始响应或任意异常文本。

`artifacts/director-runtime/ownership-block.json` 在任何可能输入前创建。只有终结回执和真实进程退出足以确认所有权时才清除。非零退出、缺少释放证据、焦点/截图异常、超时活进程或 BGI 未知状态均保留阻断，不能盲目重试或自动清除。主代理应先检查存活控制器、共享租约、BGI 实际日志与输入释放情况，再记录恢复决定。

`checkpoint` 只是请求独立验收；任何模型输出都不是成功凭证。世界任务结束必须看到实际任务结算/目标更新，并保存截图。

## 临时知识库

入口与字段详见[临时经验库说明](../data/temporary-kb/README.md)。每次 `propose` 在 API 调用前自动 `search/render` 当前目标与障碍查询，将有界上下文连同当前截图供给模型；不能只在会话首轮检索。模型可发 `consult`，将查询放入平铺决策的 `task` 字段，由主代理编排器只读检索后交下一轮，最多追加两轮。查询不发送游戏输入，命中仍须读状态、适用条件、归因与证据；不把检索供给或咨询合同当本轮API已经学会/成功识别。

```powershell
& $py -B -m uga.director kb '桥面破洞 坠水 单次0'
& $py -B -m uga.director_kb search --query '自然结束' --tag bgi
```

截至2026-12-07本次岸线01..14历史证据合并，**既有86条及ID原字节保留，19候选去重新增11条，共97条、10分类、77份来源文档、25个目录**。其中11份部分提炼、66份尚未提炼，整份人工逐项核实为0，全部来源仍`indexed_not_manually_verified`；来源编目不等于事实逐项核实。[岸线追加快照](../data/temporary-kb/director-update-shore-20261207.jsonl)、[分类目录](../data/temporary-kb/categories.md)、[候选映射及证据审计](../data/temporary-kb/shore-evidence-audit-20261207.json)保留11新ID、19候选去重理由、真实日志统计与SHA256。构建时间与来源哈希以[覆盖快照](../data/temporary-kb/coverage-manifest.json)为准，数量不是长期实时值；后续游戏轮次不在本次知识合并范围。

crystal02 把 `expected` 预期完成句错误地用作 `frame-goal`，模型自认已到；20 条 executed 中 19 批键鼠全零，只有索引 2 的后 5 切片含 W。lead 已将 host 改为未来任务前缀 `待执行目标，尚未证明到达；请根据当前画面执行：` 加 `decision.task`，[integration-tests-07.log](../artifacts/director-20261207/integration-tests-07.log) 第 200–205 行为 200 项离线 PASS。修正后的 crystal03 实际为 **12 executed＋1 interrupted**（11 批含 W/A，首批仅镜头），后图确已到左柱右晶簇缺口前、HP19803/20353；第 13 候选批含 Space，被守卫整批拒绝且 `raw_input_sent=false`。16 只是预算；crystal04 提案 task 内的“16批已上行”回顾有误，不能拿来算执行数量。后续 crystal04 W0.4 秒、gap01 A0.3 秒再 W0.8 秒只验证局部短移；gap-look01/02 两次镜头虽执行，仍遮挡，gap-look03 的双 look 仅为未执行提案。

gap-look03 原图上方缺口已有兽形敌人与红色威胁标，但 API 称无敌；随后 ambush01/02 图 HP 已由 19803 降为 6304。ambush01 API 又漏看红标，并把 31m 读成 3m，主代理独立核图纠正。ambush03 实际单 look(-900,-100)0.4 秒成功朝向白台阶；up01 实际 W1 秒后为“已到达任务区域”、HP4758/20353，台阶顶左开口约 x518,y156 可见黄头灰身兽形敌人。API 预期“HP不下降”未实现；区域提示不代表任务完成。模型描述、lead 验证与 KB 离线复核分别保留。

lead 基于 up01 **同一张 exact after 图**及哈希 `b3ecf08ac6a5301f5ab748342739c664d6777ed73d04561787a8f76132798fb7` 创建 `main_agent` 请求，既有 BGI 监督器本轮只发一次 0。后续主代理确认已终态后，KB 仅读取保存的 [BGI 回执](../artifacts/lumine2-photo-event-20261205/main-ambush-20261207-01.bgi.json)：05:55:32.594 启动、05:57:35.913 结束（约123秒），`toggles=1`、`parser.stopped=true`，但 `outcome=error`，记录检测到复苏界面及前往七天神像传送失败。被动图已显示“寻找「圣物」87m”，支持子目标推进；post-ambush 图为世界地图，不支持 BGI 胜利、复活/传送成功或世界任务完成。这里不再把本轮记为 pending，也不把异常停止写成自然战斗胜利。

恢复与补血由 `main_agent_menu_intervention` 完成，单独归 lead，不能计为 API、小模型或 BGI 成果。revive02 的确认尝试以 `client_size_changed`、`input_sent=false`、`completed=false` 拦截；lead 后续定位默认逻辑 853×480 与截图物理 1280×720 不一致。revive03 在物理像素上下文确认后窗口关闭、瑞希槽位出现极低绿条，后续补血面板亦证明其存活。DPI 修复由 `dpi-click-fix` 实施、lead 独立审查；[源码](../uga/director_external.py)第220–256行和[测试](../tests/test_director_external.py)第606–690行保留真实 resize/move 拒绝：capture 后尺寸真变时在移鼠前拒绝；移鼠后尺寸/位置真变时在 mouse-down 前拒绝，此时 `input_sent=true` 可仅表示光标已动。已有 [integration-tests-08.log](../artifacts/director-20261207/integration-tests-08.log) 第28–31行四个DPI测试ok，第207–209行为204项/1.091秒/OK；这是软件回归，不是204次实机成功。

补血按库存差计：甜甜花酿鸡 **122→115，共7份，瑞希3、奥黛塔2、万叶2，七七未用**；复苏煎蛋另计。heal05 加号点两次虽 `completed=true`，前后使用数量仍1，不能说设3成功。heal09 给奥黛塔的第三次同位确认打开“生命值已满，是否继续使用”，库存只119→117；heal10取消后仍117，没有多用第8份。食物面板绿色是实际HP，黄色为下一份预览：heal12万叶绿色约六成，heal13再用一份后四人绿条才完整。[heal13后图](../artifacts/director-20261207/game-heal-13/after.png)验证全队面板，[heal15后图](../artifacts/director-20261207/game-heal-15/after.png)验证主角色奥黛塔20353/20353、任务仍“寻找「圣物」100m”。先前地图截图不证明神像传送成功；本轮恢复成功也不证明已找到圣物或世界任务完成。KB整理过程只读原始图/receipt并核哈希，不重放菜单动作。

## 岸线测试截至14的历史状态

本节只采用[岸线只读审阅](../artifacts/director-20261207/shore-evidence-review/evidence-review.md)覆盖的01..14、recover-view01..03和recenter01共18轮。02过期无输入及12因confidence0.55<0.6被拒由lead报告；提案字段与执行产物缺失可读，但原始拒绝异常未持久化，相关KB条目保留`unverified`边界，不补造回执或重放。

04实际controls/receipt为D1秒，expected的1.6秒不是实操；10实际S0.5秒。05两次look(900,0)各0.4秒，06两次look(900,-60)各0.3秒，07三次look(900,0)各0.3秒，后图确有变化但仍100m，未验证出口；相对输入不换算角度。recover-view三轮镜头与lead中键0.08秒回正分别归因，也未证明恢复通路。01把金色随行物当拾取、08/13漏看右水、08误称角色Lumine2、14把圣物写星物均保留API反例；lead纠错不计API成功。

09真实12 executed，100→106m，结束干岩面对岩壁；11真实20 executed，106→94m，仍干岸/蓝色灌木，只有后者验证局部接近。13实际W0.6秒94→92m，离灌木后仍干岩。模型关于神像、风龙泪滴、奥塔碑及滑翔攀爬的thought不是已完成状态，也不能据此推定实际动作。

14预算25，实际**12 executed+1 interrupted**。帧0006为临水干岩93m，帧0012出现水面/潮湿91m，最终[后图](../artifacts/director-20261207/game-shore-14/proposal/after-motor.png)在浅水90m、当前奥黛塔20353/20353，违反干岸遇水即停；不是游泳/溺亡或伤害的证明。第13批前三片LMB+W被`key_forbidden`整批拒绝，`raw_input_sent=false`，没有筛出剩余W发送；controller16508清理/释放、launcher24120及子进程退出0、`ownership_known=true`均已终结，但`success_verified=false`继续保留。末批守卫生效与此前导航入水分别归档。

本组三轮motor合计**44 executed+1 interrupted**，不把02/12预算或14的25当执行次数，不当作整个项目总数。最终仍“寻找「圣物」90m”，没有本组任务结算、全队满血或新的BGI启动证明；树状物/拟攻击不等于真实战斗。后续状态未纳入本次合并，历史90m不能覆盖新鲜观察。19候选到11新ID的去重映射及校验结果见[合并审计目录](../artifacts/director-20261207/shore-kb-merge-20261207/merge-report.txt)。

当前任务记录中的两次跳跃过桥成功属于主代理辅助；Lumine2 的禁跳反例不能被改写成自主成功，也不能据此解除小模型的默认禁跳。

## 离线验证

```powershell
& $py -B -m unittest discover -s tests -p 'test_director*.py' -v
& $py -B scripts/check_director_vision.py --out '<new-evidence-directory>' --count 2
```

第一条不操作游戏、不联系真实 API。第二条会调用已授权 API，但仅生成合成图像，没有游戏输入。真实游戏短任务应在离线测试完成后逐步验收。


## 后段岸线、攀爬与地图：截至 after-teleport01 的知识整合

本节为独立历史审查及知识整理，见[审查报告](../artifacts/director-20261207/climb-map-evidence-review/evidence-review.md)与[本轮合并报告](../artifacts/director-20261207/climb-map-kb-merge-20261207/merge-report.md)。原97个ID和历史保留，13项草案合并为8条新增、5条无损增补，共105条/10分类；旧92行字节不变，5条增补保留原文字段、旧证据与原状态，原始97条另有字节备份。追加快照[13条最终记录](../data/temporary-kb/director-update-climb-map-20261207.jsonl)不另作运行时数据源。

纳入shore15..36、既存recover-view01..03/recenter02..03以及climb01..10、recenter04、map-route01..06、main-teleport01、after-teleport01。19允许可站浅水、36批准两次W普通攀爬均限当轮；不能追认14干岸任务入水合规。shore21/29各20/12 executed仍未验出口；21第13批已扩机关/宝箱，原LATE-C04“只执行本轮短目标”的归因已纠正。shore30为0 executed+1 interrupted，同批W未发，F12请求和正常清理不等于绕角成功。shore33通用错误/exit2与具体拒绝原因分列；climb09仅有后续task报告拒绝，旧门禁条目仍unverified，绝不补造原始拒绝日志。

climb04实际20批键盘仅W，但第13批称上方岩壁阻挡后仍继续，终85m无平台。climb05的40批中22批带A、122/240动作片段包含A，且改追风神瞳；终图仍85m，没有登顶/收集证明。“仅W”的提示不代表实际约束已落实，提示禁止RMB/Shift/冲刺也不能作为服从保证；本次知识整合没有修改运行时代码或硬守卫。HP20353/20353不是黄色体力弧；climb10下退后的黄弧仍在，不能说精确满体力。主监督direct横移/下退和中键视角恢复均另归主监督，不能记作Lumine自主导航。

map01主监督HUD点击虽然completed却未开地图且后图持剑；map02单次M后才明确开地下地图。map03缩放/04 observe不证明入口高度或道路连通，坐标已由lead给定。map05是任务说明及奖励预览，06才是实际锚点/可用传送按钮；主监督main-teleport01确认后仍是加载，随后独立after-teleport01图才见蓝锚点旁石台与前方桥梯、163m。该落点成功仅属主监督辅助，不是API/小模型成果，没有寻找圣物/世界任务完成或领奖证据。当前菜单helper含m只作代码快照，不赋予API或小模型地图权限，本整合未运行该脚本。

**截止163m是历史证据端点，不是主线当前状态。** lead在本整理期间继续主线；road01及以后、recenter05为随后主线，未在本轮独立审查或提炼，当前位置始终由lead新鲜观察确定。既存17/81等保存检查是旧审计，不能冒称本轮重跑；本轮实际KB离线测试与完整性结果见[验证记录](../artifacts/director-20261207/climb-map-kb-merge-20261207/integrity-validation.json)。


历史源码哈希补记：原crystal03条目引用整文件fe041cf5…，lead此前第349行提示改动后当前为4807333d…；旧记录及原SHA保留，本次未改源码。该单一既存差异单列于[完整SHA说明](../artifacts/director-20261207/climb-map-kb-merge-20261207/historical-source-hash-note.json)，不冒称所有历史代码引用与当前文件相符；本次新增/增补证据仍逐一校验当前SHA。


## 道路至室内知识合并（独立历史截止 room03）

本轮按已批方案保留原105个ID/顺序，7新增+12历史保留增补，共112条/10分类；93原行字节不变，12增补保留旧文本/标签/证据前缀及原状态/日期/置信度。见[19条最终快照](../data/temporary-kb/director-update-road-room-20261207.jsonl)、[映射及证据审计](../data/temporary-kb/road-room-evidence-audit-20261207.json)和[合并报告](../artifacts/director-20261207/road-room-kb-merge-20261207/merge-report.md)。

范围为road01..31、recenter05、map-road01/02/close01、room01..03共38目录。九motor146 executed+6 interrupted，23份direct提案与主监督两M/中键3回执另计；退出0、释放与161项保存BGI stopped均不证明目标达成或实时状态。room03历史图仍寻找圣物44m、书架黄晶室内；无本组圣物获得/任务结算证据。**44m是历史截止，room04以后/relic-stairs等后续主线不入本次经验，当前位置由lead新鲜观察确定。**

保留七点边界：01/03/08保存motor-task未显列RMB/Shift，10起新前缀才显列，硬门禁不等于早轮所见提示；07根task/approval仅W、API转交“以W”弱化、7个D片段与局部桥面推进并存；11/19跳墙/传送thought分别对应S、D/S、A/W，不能算已发生；10/22追箱技能未达目标、26首Alt全挡0 executed；24过期仍仅25 task报告、无原expiry异常，17只证明required_fields协议失败不推具体缺字段；27/31完整预设、28/30 API缩短、room01 API选原语与lead非人类用户分别归因；room03只固化蓝色多尖星与环纹可见，不固化尖数/攻略白星/机关/圣物身份，攻略与路线条目仍unverified。

人类可查[分类目录](../data/temporary-kb/categories.md)或`python -m uga.director_kb search --query "road24 过期 只有报告" --tag ownership`；API仍每次propose前自动search/render，consult用task填查询、最多追加两轮，只读、不发游戏输入。查询命中须联读状态/条件/归因，不当成当前画面或实战学会。

旧源码SHA差异保留历史：director.py旧引用与当前提示版本不同；main_ui_once.py在本轮前由root加v，旧m快照引用保留旧SHA。本次未回写这两个helper或生产源码；本次新追加证据逐一匹配，详见[哈希审计](../artifacts/director-20261207/road-room-kb-merge-20261207/evidence-hashes.json)。实际单测、检索与保护文件校验见[验证记录](../artifacts/director-20261207/road-room-kb-merge-20261207/integrity-validation.json)。本整理没有游戏/桌面/BGI/API操作。


## 圣物厅路线知识正式合并（固定历史截止 choice01）

本轮保留原112个ID/顺序及历史字段，21候选去重为9新增、7历史保留扩展，共121条/10分类；105原行字节不变，7条扩展保留旧文本/标签/证据前缀与旧status/category/date/confidence。[16项最终记录快照](../data/temporary-kb/director-update-hall-route-20261207.jsonl)、[逐候选映射和证据审计](../data/temporary-kb/hall-route-evidence-audit-20261207.json)、[本轮合并报告](../artifacts/director-20261207/hall-route-kb-merge-20261207/merge-report.md)记录基线、保护hash与最小改动。

固定范围仅room04..07/exit01、bridge01..11、V01、stairs-revisit01..08、upper01..13、window01..05、hall01..04及dialogue01/auto01/check01/choice01；独立审阅51目录292原文件、3参考MD，55个PNG逐图核验。后来的waypoint/beam/side-room/lower-path不在本次知识整理范围，历史距离不代表主线当前位置。

保留真实纠错：宝箱平台终点断言来自不完整巡视，revisit04右侧第二宽梯及05/08上行图反证；upper06才在本段留存终图完整发现上层拱门；window05才看清门槛后连续下行石梯，hall01/02局部下梯有图。room04..07只look仍不能穷尽全部出口。

hall03只look400+W1秒后黑场，须结合hall04派蒙“闪闪发光的东西”确认剧情；格林“看来那个就是树心”、斯露德“圣物被封存在奇怪台座”及荧光束流回应仅为介绍/推进。截至choice01没有获物弹窗、背包确认、台座解锁结果或任务/奖励结算，旧攻略条目保持unverified。

35helper外层main_agent_direct_intervention/内层api_director_direct与7主代理预设API提案分层保留，不计API自主路线成功；另4菜单输入，合46批，包装不重复计。bridge04首次缺JSON引号原回执native_call_started=false/input_sent=false；读回拒绝并修复后的全新目录单次调用不叫盲重试。V仅一次且未见新导线；3张click-002截图编号不增加click_count=1。释放/clear授权只按历史终回执，不替代当前控制权核验。

API仍每次propose前自动search/render；consult用task字段传查询、最多追加两轮，只读不发游戏输入。方法与生产代码保持，本轮仅本地KB测试和检索，未调用API、游戏、桌面、BGI或活ownership；完整验证见[验证记录](../artifacts/director-20261207/hall-route-kb-merge-20261207/integrity-validation.json)。来源目录以冻结86旧来源加本次5份明确MD增量维护，不全量遍历活动artifacts，也不声称当前全仓库已发现或逐项核实。
