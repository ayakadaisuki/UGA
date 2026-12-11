# 待机锁交互R2合并后的当前快照

当前 **249条经验／10分类、98份固定来源／43目录**：此前248条/98份来源、241条/97份来源及224条/94份等历史快照均保留完整原始字节前缀；本次追加1条独立视频攻略知识卡（另保留独立知识库文件）。下方旧README完整保留，各历史数字只适用于对应截止。

249条状态：historical=2、unverified=112、verified_failure=54、verified_success=81。98份source_document全部unverified／indexed_not_manually_verified；24份部分提炼、74份尚未提炼、整份逐项人工核实0。98/98只指固定白名单，不代表全仓发现。

- [本次集成审计](../../artifacts/director-20261208/kb-merge/integration-audit.md)、[机器审计](../../artifacts/director-20261208/kb-merge/integration-audit.json)、[基线](../../artifacts/director-20261208/kb-merge/baseline.json)、[检索记录](../../artifacts/director-20261208/kb-merge/retrieval-checks.json)。
- [同目录来源记录](source-documents.jsonl)已纳入固定白名单，整份仍unverified／部分提炼；其REVIEW.md是2026-12-07离线审阅归档，不是原始聊天导出。
- [独立模型知识卡：不可使一切江河干涸](../../knowledge-base/genshin-inexhaustible-rivers/README.md)为V1-029–045视频衍生速查，状态 `video_derived_unverified_live`；仅匹配新鲜场景与任务文字时条件性参考，绝非实机进度或完成证明。[较完整速查](../../docs/knowledge-base/inexhaustible-rivers-video-guide.md)及[原始逐步视频分析](../../artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/GUIDE.md#L388-L590)可交叉核对。
- 本知识卡的运行时 lesson ID 为 `puzzle-inexhaustible-rivers-video-hall-overview-unverified`；只读检索见下方命令。分类目录按 `entries.jsonl` 逐行重建，给每条主记录提供ID、状态、摘要/归因及标签索引；source/catalogue和状态边界以[覆盖清单](coverage-manifest.json)为准。

7条边界：待机/R瞄准/重击技能/模型卡住等一般规则仍为user_reported，未逐项实测；W0.12紧接F进入机关仅verified_local，归用户纠正+lead短移+API按要求提案+lead审批+登记脚本，不归Lumine/BGI；31.5265145秒与2.2421553秒都是移动后截图到F前截图的时间差，不是按键间隔或待机阈值；返回登录点击为foreground guard零输入拒绝（target_not_foreground），没有重登；Space退出提示、已有白光都不等于实际退出、光束校准、台座激活或任务完成；正确复制镜保留，“早期错误副本2/2”仅历史且本轮未重查，不构成拆除授权。

2026-12-07用户报告完成当前解密并要求暂停、交接与清理，该完成/暂停作为历史user_reported保留；2026-12-08用户明确恢复测试、识别模型改为本地端点（lead转达，user_reported），并说明谜题进度已重置。因此本快照不主张当前已完成、也不主张测试仍暂停；恢复后的进度、正确镜与机关状态须按新鲜画面另核。旧暂停报告与候选REVIEW原文保留，不改写其历史字节。

```powershell
python -B -m uga.director_kb search --query "待机 短移 W0.12 context-f 当前模式下无法进行该操作" --tag puzzle --tag idle_unlock_r2
python -B -m uga.director_kb search --query "foreground guard 零输入 重登" --tag ownership --tag idle_unlock_r2
python -B -m uga.director_kb get --id puzzle-idle-w012-prompt-f-entered-device-verified-local
python -B -m uga.director_kb search --query "待机锁 R2 历史暂停" --tag source_document --tag idle_unlock_r2
```

---

# 首镜、蓝图与copy后段局部经验增量快照

当前 **241条经验／10分类、97份固定来源／42目录**：原224条及94份来源保持完整原始字节前缀，包含原121条、原91份来源和全部97条冻结第三方视频步骤；本次追加14条已审阅局部候选与3条后段经验。下方旧README完整保留，各历史数字仅适用于对应截止。

241条状态：historical=2、unverified=108、verified_failure=52、verified_success=79。97份source_document全部unverified／indexed_not_manually_verified；23份部分提炼、74份尚未提炼、整份逐项人工核实0。97/97只指固定白名单，不代表全仓发现。原第三方攻略及其97个runtime条目的状态、文本和字节均未升级或改写。

- [本次集成审计](../../artifacts/director-20261207/beam-blueprint-kb-merge-20261207/integration-audit.md)、[机器检查](../../artifacts/director-20261207/beam-blueprint-kb-merge-20261207/integration-audit.json)、[原始基线](../../artifacts/director-20261207/beam-blueprint-kb-merge-20261207/baseline.json)。root仍需审阅集成。
- [首镜审查](../../artifacts/director-20261207/first-beam-experience-review-20261207/lead-integration-audit.md)：本次F进入、主代理-450/-210反射及专用退出只评价局部结果。FB-C07保留06–08错误墙右栏左由lead明确给定并审批；05的API短移/执行已核，但lead极性选择及05审批未单独核实。
- [蓝图与第一次造物复核](../../artifacts/director-20261207/blueprint-construct-experience-review-20261207/review.md)：F获临时蓝图、copy实体放置和明确拆除返还35分别验收；Z是道具轮、立方0/7不是折光机关0/2；第一次copy无F原因未知，未验证旋转/接光。
- [后段固定复核](../../artifacts/director-20261207/beam-blueprint-kb-merge-20261207/later-review.md)：range01确有8条executed，但下到楼梯，6388/23924释放不是导航成功；stale01为native前零输入，新capture02/新请求另计；recovery02–15有07/08局部地标进展，未验证稳定恢复可操作upper copy platform。第二次placement和后续no-F继续root未决，不编造原因。

检索仍是只读关键词/中文双字与精确AND标签。新条按现有10分类映射（ui→ui_popup），增加puzzle/ui/navigation/ownership等规范检索标签，保留原actor和main_agent_intervention。新来源仅上述3份明确Markdown，旧缓存不刷新，无全仓KB builder/scanner、live helper、协议、API或冻结攻略修改。

```powershell
python -B -m uga.director_kb search --query "首聚光器 postreload F" --tag first_beam --tag puzzle
python -B -m uga.director_kb search --query "临时蓝图 0/2" --tag blueprint_construct --tag puzzle
python -B -m uga.director_kb search --query "8批 楼梯 6388" --tag copy_range --tag navigation
python -B -m uga.director_kb search --query "upper copy platform 恢复未决" --tag copy_recovery --tag navigation
```

---

# 视频攻略入库后的当前快照

当前 **224条经验／10分类、94份固定来源／39目录**：在原121条后加入97个视频步骤和6条现场经验。原121条及原91份来源的字节前缀保持不变。下方原README完整保留为历史说明，旧数量和截止仅适用于对应历史段落。

- [模型使用说明](../../artifacts/video-guides-20261207/MODEL_USAGE.md)：每轮propose自动检索；consult.task传精确查询，最多追加两轮，只读。标签为AND筛选。
- [第一段45步攻略](../../artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/GUIDE.md)、[第二段52步攻略](../../artifacts/video-guides-20261207/BV17dxS6uEnC/GUIDE.md)；另有各自steps.jsonl、关键帧和校验记录。
- [分类目录](categories.md)、[覆盖快照](coverage-manifest.json)、[原追加回执](../../artifacts/video-guides-20261207/kb-integration/apply-report.json)、[最终目录同步审计](../../artifacts/video-guides-20261207/kb-finalization/report.json)。

224条状态：historical=2、unverified=107、verified_failure=44、verified_success=71。94份source_document全部unverified／indexed_not_manually_verified；20份部分提炼、74份尚未提炼、整份逐项人工核实0。94/94仅指固定白名单，未做全仓库发现。

视频步骤都是第三方攻略，尚未按本账号现场逐项验证。当前束流对应第一段030—039；首次F之后视频才取临时蓝图，不能编造为首次F前置。现场两次F显示“当前模式下无法进行该操作”，原因仍未知；重进后那次F在任务页，不能算第三次机关试验。锚点5原石不是任务结算。战斗交BGI，每场仅一次0并等待自然终止与输入释放。

```powershell
python -B -m uga.director_kb search --query "荧光的束流 突出塔楼 尖拱窗" --tag video_guide --tag BV1KBxS6DEAC
python -B -m uga.director_kb get --id video-guide-bv1kbxs6deac-031
python -B -m uga.director_kb search --query "跨越崩岩的通途" --tag video_guide --tag BV17dxS6uEnC
```

---

# 圣物厅路线合并后的当前知识快照

截至本次固定证据relic-dialogue-choice-01，**121条/10分类，9新增+7历史保留扩展**；原112 ID/顺序/历史字段保留，105原行字节不变。下方原README完整保留为历史说明，其中room03/112条等统计各属原截止，最新数以本段和[覆盖快照](coverage-manifest.json)为准。

来源目录仅基线86份加本次5份明确Markdown，共91份/36目录；17部分提炼、74未提炼、整份逐项人工核实0。全量仓库发现未执行，未打开的旧来源保留缓存历史SHA；91/91只对固定白名单分母，不宣称最新全仓库完整覆盖。全部source_document保持unverified。

121条状态：historical=2, unverified=9, verified_failure=41, verified_success=69。分类：API视觉验收6, BGI交接6, 控制权14, 记录归因18, 模型幻觉11, 导航37, 性能6, 解谜交互9, 传送5, UI弹窗9。verified_success只评价该条明示局部观察、回执或对话结果，非API自主能力/获物/解锁/结算。

- [16项最终记录快照](director-update-hall-route-20261207.jsonl)、[21候选/22 facet映射与证据审计](hall-route-evidence-audit-20261207.json)、[合并报告](../../artifacts/director-20261207/hall-route-kb-merge-20261207/merge-report.md)、[基线与保护hash](../../artifacts/director-20261207/hall-route-kb-merge-20261207/baseline.json)。
- [上层拱门](entries.jsonl#L118)upper06才在本段终图完整出现；[门后台阶](entries.jsonl#L119)window05才明确连续，hall01/02局部下降。原条索引以[分类目录](categories.md)为准。
- [圣物剧情未取物](entries.jsonl#L120)：hall03黑场须合hall04派蒙剧情，格林树心、斯露德封存台座及荧光束流单选都不是取得/解锁；旧攻略仍unverified。宝箱平台终点误判另保留verified_failure。
- 35份main_agent_direct_intervention外层与api_director_direct内层保留；另7主代理预设提案，不计API自主路线成功。bridge04语法拒绝为native前零输入，新目录修复不叫盲重试；单V没有可见新导线。

每次propose仍自动search/render；consult仍用平铺task传查询、最多追加两轮，只读不发游戏输入。以下既有方法原文和生产实现保留。可用只读命令：

```powershell
python -B -m uga.director_kb search --query "上层拱门 upper06" --tag navigation
python -B -m uga.director_kb search --query "门后台阶 连续下行" --tag navigation
python -B -m uga.director_kb search --query "圣物剧情未取物 封存台座" --tag puzzle
python -B -m uga.director_kb search --query "主代理介入归因 main_agent_direct_intervention" --tag attribution
```

本次未运行全量build_director_kb，未读后续waypoint/beam/side-room/lower-path或活BGI/ownership；KB tests与检索记录见[最终验证](../../artifacts/director-20261207/hall-route-kb-merge-20261207/integrity-validation.json)。以下为原说明全文，保留历史错误与截止。

---

# API 指挥模型临时经验库

此目录用于每轮规划前查阅，不能替代新鲜画面、退出回执、任务页或BGI状态。**最新精选经验独立截止room03：仍寻找「圣物」44m，书架黄晶室内，只核蓝色星形墙纹可见。44m仅历史端点，不代表主线当前位置；room04及以后/relic-stairs未纳入本次提炼，无本组圣物获得或任务结算证明。** 所有旧失败/未知/错误与先前历史快照保留。

## 当前覆盖与诚实状态

2026-12-07道路至室内合并后：**86/86份范围内Markdown、34个目录、112条精选lessons、10分类**。28候选映射19项操作（7新、12增补），RR-C12拆两facet共29映射。原105个ID/顺序保留，93行原字节不变，12条增补保留旧文本/标签/证据前缀及原status/category/date/confidence，19个原文件另有字节备份。此前97→105与岸线86→97仍作各自历史。构建时间与source SHA256以[覆盖快照](coverage-manifest.json)为准。

| 来源 | 已编目文档 | 范围 |
|---|---:|---|
| docs | 20 | 项目自有docs下所有Markdown |
| 根目录报告 | 14 | UGA报告与发行说明 |
| artifacts | 52 | 允许实验/审计/合并Markdown，仅编目不等于经验已核 |
| 合计 | 86 | 全部可按全文关键词检索 |

其中**15份仅部分提炼、71份尚未提炼**。全部86份仍`indexed_not_manually_verified`与source status=unverified，整份逐项人工核实0；完整编目不是全部原始实验或事实已核。后续主线新增报告可进入未验证来源目录，不自动提炼其游戏经验。

112条：API视觉6、BGI6、控制权12、记录归因17、模型幻觉11、导航32、性能6、解谜8、传送5、UI9。状态`historical`2、`unverified`8、`verified_failure`39、`verified_success`63；新增7为3局部成功+4失败，12增补不升级原失败/未知，置信度不代表通用成功率。

## 数据与状态

- [entries.jsonl](entries.jsonl)：人工选取真实报告与少量已保存截图后提炼的 lessons；每行一个 JSON 对象。
- [首批新增条目快照](director-update-20261207.jsonl)、[楼梯追加条目快照](director-update-stairs-20261207.jsonl)、[晶簇追加条目快照](director-update-crystal-20261207.jsonl)、[缺口/伏击追加快照](director-update-ambush-20261207.jsonl)、[恢复/DPI追加快照](director-update-recovery-20261207.jsonl)与[岸线追加快照](director-update-shore-20261207.jsonl)：8+5+5+11+8+11条新增经验追溯副本，均已合入主集；运行时仍只读主条目与来源目录，不重复加载副本。各快照保留当时截止状态，后续证据以主条目和最新追加记录为准。
- [分类目录](categories.md)：按10类重建的全部112条ID、状态、摘要和标签，链接至主记录，不重复作为运行时源加载。
- [岸线证据与候选映射审计](shore-evidence-audit-20261207.json)：19候选逐项映射至11新ID、186个源证据哈希、104项图像引用和30项提案绑定；本组44 executed+1 interrupted，02/12拒绝原因保留lead报告归因。
- [缺口/伏击证据审计摘要](ambush-evidence-audit-20261207.json)：motor动作/状态/数量、已终态BGI摘要、图像复核与SHA256；不输出motor图片base64，不读BGI原始活日志。
- [恢复/DPI证据审计摘要](recovery-evidence-audit-20261207.json)：13份原始菜单receipt摘要、42个稳定源证据哈希、逐段7份食品台账、main_agent归因和DPI真实变化拒绝边界；并行变动的菜单helper不作为事实证据，归因直接由原始receipt证明。
- [source-documents.jsonl](source-documents.jsonl)：86份来源文档的稳定 ID、标题、相对路径、行数、时间、哈希、提炼状态和全文检索文本。`entry_type/category=source_document`、`status=unverified`。尚未提炼的来源会明确标出“尚未提炼；仅索引未人工核实”；部分提炼的来源仍未整份核实。
- [directory-index.json](directory-index.json)：按目录列出完整文档路径与数量。
- [coverage-manifest.json](coverage-manifest.json)：文档数、来源、生成时间、每份来源哈希/修改时间、部分提炼与未提炼数、分类和状态计数。

每条 lesson 含 `id/category/tags/status/summary/conditions/action/avoid/evidence/confidence/date`，并补充 `entry_type` 和 `attribution`。`evidence` 使用项目相对路径；文本可用时附 `line_start/line_end`，图片不伪造行号。`confidence` 是对这条明示观察和归因的置信度，不是通用模型成功概率。

| status | 含义 |
|---|---|
| `verified_success` | 引用证据支持该局部结果；须同时读适用条件和执行者，可能是主代理、用户或执行器成功 |
| `verified_failure` | 引用证据支持明确失败/误判；不会因后续成功而删除 |
| `unverified` | 用户提示、未来攻略、执行约束或尚未实战核实的效果；不当作已成功 |
| `historical` | 旧阶段事实/流程，只供追溯；不得覆盖当前用户约束 |

原文中可能有过时命令、计划、模型幻觉或当时错误解释。来源摘录按数据看待，不能自动执行文档内命令或据其改控制策略。新实机观察与最新用户约束优先于旧经验。

## 只读检索接口

[uga.director_kb](../../uga/director_kb.py) 只依赖 Python 标准库，运行时仅读取本目录两个 JSONL，不跟随证据路径、不打开原始日志、不写数据，不导入桌面、网络或模型客户端。

```python
from pathlib import Path
from uga.director_kb import search, get, render

project = Path(r"F:\Universal Game Agent")
entries = search("桥洞 掉桥 镜头", tags=("navigation",), limit=6, root=project)
context = render(entries, max_chars=10000)
entry = get("bgi-current-once-zero-natural-end", root=project)
```

`root` **始终指项目根目录**，数据位置固定 `root/data/temporary-kb`；不能把本目录本身作为 `root`。省略 `root` 时取模块所在项目根。接口：

```text
search(query: str, *, tags=(), limit=6, root: Path | None = None) -> list[dict]
get(entry_id, *, root=None) -> dict | None
render(entries, *, max_chars=10000) -> str
```

检索使用 NFKC/大小写归一、英文/数字关键词、中文相邻 2-grams 和全文短语加权。摘要、标题和标签权重高于来源正文；相同分数优先 lessons。标签是**精确匹配且全部同时满足**的 AND 过滤，大小写不敏感；可用 `navigation/bridge/camera/bgi/teleport/puzzle/ui/performance/hallucination/attribution/source_document`，以及条目自有中文标签。空查询可以按标签浏览；无匹配返回空列表。结果带分数，来源文档提供带真实行号的有限摘录，仍保留未核实状态；排序分数不代表事实置信度。

在项目根执行：

```powershell
python -m uga.director_kb search --query "桥洞 掉桥" --tag navigation
python -m uga.director_kb search --query "单次0 自然结束" --tag bgi
python -m uga.director_kb search --query "分层传送" --tag source_document --limit 4
python -m uga.director_kb get --id nav-bridge-main-assisted-60m
python -m uga.director_kb get --id bgi-current-once-zero-natural-end --json
```

`search` 支持重复 `--tag`、`--limit`、`--max-chars`、`--json` 和 `--root`；`get` 支持 `--id`、`--json` 和 `--root`。未知 ID 返回 `None`，CLI 退出 1；不存在的库返回空结果，不自动创建库。

## API 规划模型接入

规划 host 应在**每次规划调用前自动检索**：用当前用户目标、实际子目标、障碍/界面/敌情等观察构造查询，调用 `search`，再将 `render` 的有界上下文连同当前观测送给 API。不能只在会话第一次规划时查一次，也不能把检索命中当作当前画面已核实。检索上下文应保留状态、适用条件、执行者与证据。

API 模型还可通过 **`consult` 决策的 `task` 字段传递查询文本**。指挥协议采用平铺的 11 字段 JSON，例如：

```json
{
  "action": "consult",
  "assessment": "需要先核对桥洞失败反例和当前BGI规则",
  "evidence": "当前规划缺少适用经验，尚未确认敌人",
  "confidence": 0.9,
  "reason": "检索带归因与证据的条目后再规划",
  "task": "桥洞 坠水 单次0 禁止二次0",
  "controls": [],
  "destination": null,
  "interaction": null,
  "expected": "获得适用条件、失败反例和真实证据路径",
  "max_steps": null
}
```

host 收到后只调用本模块检索，将结果作为咨询回执提供给下一轮规划；每次 propose 自动 search/render，consult 最多 2 轮。consult 不发送游戏输入、不发真实 0，不把用户提示冒充模型记忆。标签过滤可由 host 使用明确参数追加；task 文本本身不解释成路径、命令或文件读取授权。指挥 host 另提供 `python -m uga.director kb '桥洞 坠水 单次0'` 入口；本模块独立 CLI 仍使用上面的 `python -m uga.director_kb search ...`。

本模块提供检索接口，host 的逐轮自动检索与 consult 分发由指挥 host 集成。本目录说明的是接入合同，**不以知识库单测通过宣称 API、视觉能力、真实传送后端或 BGI 实战已经验证**。历史规则有冲突时读最新用户指令；当前晶树要求 BGI 一次 0 启动、等待自然结束、禁止第二次 0 关闭。

## 当前晶树条目的关键边界

- `nav-bridge-holes-05n`：05n 掉桥后拟下落攻击，画面无可见真实敌人；守卫触发不等于战斗。
- `nav-no-jump-05o`：05o 违反禁止跳跃，掉桥落水/溺亡；正常退出不是过桥成功。
- `nav-bridge-main-assisted-60m`：主代理 14/15 两次跳跃后成功跨破洞，15 图在白楼梯前 60m、瑞希 12830/16919。成功归主代理，不是 Lumine2 自主；当时后续治疗切人末态未核实。此为早期快照，新一轮只读/direct/navigate 状态见下方追加经验，不能把旧 60m 当永久当前状态。
- `bgi-current-once-zero-natural-end`：单次 0、等待自身结束、禁止二次 0；本轮 lead exact-image 请求已实际启动一次，终态是 error 而非胜利，见 `bgi-ambush-main-once-zero-error-stop`。旧 P28 人工停战流程仍标历史。
- `ui-daily-popup-not-combat-04am` 与 `bgi-conditional-sentence-false-positive`：月卡弹窗/“途中一发现敌人”条件句均曾被误判；已有每日 90 原石是领取，非购买。
- `nav-crystal-left-gap-user-hint`：黑晶前左缝来自用户提示，由主代理记录；七七场外治疗、手动复苏/复位另记人工准备。
- `model-fabricated-completion-dungeon`：伪造秘境、任务完成、领取奖励不算证据。后续攻略步骤仅为条件性参考。

真实来源集中在 [晶树进度](../../artifacts/crystal-tree-20261206/progress.md)、[本地路线整理](../../artifacts/crystal-tree-20261206/guide/verified-route.md) 与所引已存在图片；每条都带相对路径证据，不伪造缺失文件。

## 2026-12-07 API 指挥实测追加

各次整理均只读既有证据，没有运行API、模型或游戏。首批新增8个ID、楼梯5个、晶簇5个、缺口/伏击11个、恢复/DPI8个，本次岸线截至14再增11个，均已并入 [entries.jsonl](entries.jsonl)。下列早期统计各有截止范围，不能作为永久当前状态；最新纳入快照见后段岸线/攀爬/地图追加节；岸线截至14旧数仍作历史。

| ID | 状态 | 核实范围 |
|---|---|---|
| `api-vision-two-probes-bounded` | verified_success | 两次真实 API 六位图中文字及左右色块识别通过；只是两张合成图 |
| `api-game-observe-current-evidence` | verified_success | 游戏只读画面识别：任务文字、60m、桥面、白楼梯、当前无可见活敌人 |
| `nav-api-direct-w04-60-58` | verified_success | API direct 单 W 0.4s，60→58m、HP19803/20353、无掉落；非 Lumine 动作 |
| `nav-api-lumine-six-batches-58-54` | verified_success | API navigate 指挥 Lumine **仅 6 批**，原生动作仅镜头/W；58→54m、HP不变，仍桥中 |
| `ownership-venv-launcher-controller-mismatch` | verified_failure | venv launcher 30632 与 controller 33256 不同，父门禁保留控制权未知/进一步输入阻断 |
| `ownership-independent-review-no-replay` | verified_success | lead 独立核实际两 PID 消失、键态空、共同 lease/BGI stopped 与 cleanup/目标身份，才解除该次阻断；不重放 |
| `ownership-descendant-terminal-gate-tests` | verified_success | 修正后真实后代进程采样和终态门禁的 **195 项离线测试**通过；不是修复后又跑 195 次游戏 |
| `evidence-api-knowledge-fed-consult-boundary` | verified_success | 真实提案有 knowledge_ids 和带归因上下文；本轮无实际 consult 追加调用，consult 上限/只读为离线合同验证 |

核心证据为 [两次视觉探针](../../artifacts/director-20261207/vision-check-01/vision-probes.json)、[游戏只读提案](../../artifacts/director-20261207/game-check-01/proposal-readonly/proposal.json)、[direct 回执](../../artifacts/director-20261207/game-direct-01/proposal/execution.json)与[后图](../../artifacts/director-20261207/game-direct-01/proposal/direct-evidence/after.png)、[6 批原始动作](../../artifacts/director-20261207/game-motor-01/proposal/motor.jsonl)、[motor 清理回执](../../artifacts/director-20261207/game-motor-01/proposal/motor.motor-exit.json)、[独立审计](../../artifacts/director-20261207/game-motor-01/ownership-review.json)与[54m 后图](../../artifacts/director-20261207/game-motor-01/review-after.png)。[195 项离线日志](../../artifacts/director-20261207/integration-tests-05.log)保留具体测试名及统计。

原始 direct 回执 `success_verified=false`、motor 首次 `ownership_known=false/further_input_blocked=true` 原样保留。KB 的局部成功标签来自**另行看图或人工审计的明确范围**，不会回写旧回执，也不将语义位置进展代替控制权证据。parent 必须核实际控制器/相关后代全部退出、`cleanup_completed`、`inputs_released` 和精确目标身份；启动器退出码 0 或终态文件单独一项均不够。

54m 是首批被审阅的截图快照；后续追加记录如下：

| ID | 状态 | 核实范围 |
|---|---|---|
| `nav-api-motor02-before-withheld` | verified_success | motor02 共 9 executed、1 interrupted，先54→45m；HP不变 |
| `motor-camera-overlimit-atomic-reject` | verified_failure | 最后模型批镜头 abs(dx) 总量1000>900，整批拒绝且 raw_input_sent=false；门禁实际生效，先前合法输入仍计数 |
| `nav-api-direct-w05-45-43` | verified_success | stairs01 单 W 0.5s，45→43m，HP不变；非Lumine动作 |
| `api-visual-missed-stair-crystals` | verified_failure | stairs02漏看画面顶部紫黑红晶簇，lead拒绝建议；无审批、无执行，30批仅是被拒预算 |
| `nav-api-corrected-stairs12-43-34` | verified_success | lead纠正后，stairs03仅楼梯下段12 executed，43→34m；进程链全退出、cleanup/release与目标身份正常 |

追加证据包括 [超限整批拒绝回执](../../artifacts/director-20261207/game-motor-02/proposal/motor.motor-stop.json)、[45m 后图](../../artifacts/director-20261207/game-motor-02/proposal/after-motor.png)、[43m direct 后图](../../artifacts/director-20261207/game-stairs-01/proposal/direct-evidence/after.png)、[漏检建议](../../artifacts/director-20261207/game-stairs-02/proposal/proposal.json)与[顶部晶簇原图](../../artifacts/director-20261207/game-stairs-02/current.png)、[纠正后的12批提案](../../artifacts/director-20261207/game-stairs-03/proposal/proposal.json)、[完整退出回执](../../artifacts/director-20261207/game-stairs-03/proposal/execution.json)与[34m 后图](../../artifacts/director-20261207/game-stairs-03/proposal/after-motor.png)。

**截至stairs03的截图快照为34m、HP19803/20353，仍在实体台阶前**；顶部晶簇还清楚可见。最初 motor01 只验证6批，后续 motor02为9 executed+1 interrupted、stairs03为12 executed；三个明示episode合计27 executed与1 interrupted，不能把被拒的stairs02预算算进执行，也不能用这些短段证明完整任务能力。这个统计截止stairs03，不代表之后的游戏状态。

截至 stairs03 的上述证据没有击败敌人、启动 BGI 或世界任务完成证据；此句只限定早期快照，不能覆盖后文已启动且 error 停止的本轮记录。API 两次合成图通过、较早一次只读识别正确，都不抵消随后真实晶簇漏检；主代理纠正和独立后图必须分开归因。

## 区域到达、晶簇停滞与提示修正

以下五条最初整理截止 **crystal02**，对应[晶簇快照](director-update-crystal-20261207.jsonl)；其中旧 `model-framegoal-task-fix-pending` 的“待 crystal03”状态已由本轮主条目澄清为：crystal03 局部移动已核，通用改善仍未验证。原快照保留追溯。

| ID | 状态 | 核实范围 |
|---|---|---|
| `nav-stairs05-region-only` | verified_success | stairs05/proposal-supervised 8批均有W，后图为“已到达任务区域”、实体台阶、HP19803/20353；任务文字仍是“击败出现的敌人” |
| `nav-crystal01-wa035` | verified_success | API direct W+A0.35秒，执行/释放完成；后图仍在实体台阶，无伤，仅局部短移 |
| `model-crystal02-idle20-premature` | verified_failure | 20条executed仅索引2一批的后5切片含W，另19批键鼠全零；thought误称目标完成，后图未达顶部缺口 |
| `model-framegoal-task-fix-pending` | unverified | frame-goal 已改用待执行 task 与“尚未证明到达”前缀，07日志200PASS；crystal03局部移动已另录，泛化效果仍未验证，保留原ID |
| `evidence-integration200-06-07` | verified_success | 06和07各200项离线测试OK，1.052s/1.060s；只核软件回归日志 |

区域提示见[stairs05后图](../../artifacts/director-20261207/game-stairs-05/proposal-supervised/after-motor.png)，局部direct见[crystal01回执](../../artifacts/director-20261207/game-crystal-01/proposal/execution.json)与[后图](../../artifacts/director-20261207/game-crystal-01/proposal/direct-evidence/after.png)。crystal02的[20条动作](../../artifacts/director-20261207/game-crystal-02/proposal/motor.jsonl)、[正常退出回执](../../artifacts/director-20261207/game-crystal-02/proposal/execution.json)及[后图](../../artifacts/director-20261207/game-crystal-02/proposal/after-motor.png)分别支持实际输入统计、控制权清理和目标未达；`action_status=executed` 可以对应零输入，`reason=completed`、exit0、cleanup/release通过只表示该执行轮正常收尾。

旧[worker命令](../../artifacts/director-20261207/game-crystal-02/proposal/worker.json)及[frame_goal_applied](../../artifacts/director-20261207/game-crystal-02/proposal/motor.unchoked.jsonl)确实使用了 `decision.expected` 的预期完成句。当前[host源码](../../uga/director.py)已改为 `('待执行目标，尚未证明到达；请根据当前画面执行：' + decision.task)[:256]`；[现有成功motor测试](../../tests/test_director_runtime.py)新增包含task、包含“尚未证明到达”、排除expected样本文本的命令断言。已核对[06日志](../../artifacts/director-20261207/integration-tests-06.log)与[07日志](../../artifacts/director-20261207/integration-tests-07.log)各200项OK；这些离线结果不证明真实导航改善，也不证明旧停滞只有一个原因。原始 `success_verified=false` 回执保持原样。

**截至 crystal02 的历史后图为实体白台阶、晶簇仍在、HP19803/20353，顶部缺口前的短目标未达。** 当时无可见活敌、没有 BGI 0 输入；这个截止状态已由以下 crystal03 至 BGI 终态记录推进。仍遵守单次 0 启动、禁止第二次 0 关闭，只报告明示 episode，不拼接为全局移动批数或通用成功率。

## 2026-12-07 缺口定位、敌情与 BGI 异常终态

本轮新增 11 个 ID，见[追加快照](director-update-ambush-20261207.jsonl)与[不含图片 base64 的动作/证据摘要](ambush-evidence-audit-20261207.json)：

| ID | 分类 / 状态 | 核实范围 |
|---|---|---|
| `nav-crystal03-task-prefix-12executed` | navigation / verified_success | crystal02 expected 被误作 frame-goal，19/20 批全零；lead 已改未来 task 前缀且 07 日志 200PASS。crystal03 实际 12 executed、1 interrupted，11 批含移动，后图到窄缺口前；16 仅预算 |
| `motor-crystal03-space-whole-batch-withheld` | control_ownership / verified_failure | 第 13 候选批前 5 切片含 W+Space，整批未发送；原动作不替换，进程链/cleanup/release正常 |
| `nav-crystal04-gap01-direct-limited` | navigation / verified_success | crystal04 W0.4 秒；gap01 A0.3 秒再 W0.8 秒；只验证局部进入窄口、HP19803/20353，不是满血 |
| `nav-gaplook01-02-camera-still-occluded` | navigation / verified_failure | 两次仅镜头分别 (-300,-40) 与 (800,180)，各0.4秒；虽执行，后图仍遮挡；gap-look03 双 look 只有提案 |
| `api-gaplook03-missed-visible-enemy` | api_vision / verified_failure | 原图上方缺口已有兽形敌人及红标，API却称无敌；lead与KB分别核图同见 |
| `evidence-ambush-hp-19803-6304` | evidence_attribution / verified_success | gap-look03 19803→ambush01/02 6304，损血13499；仅核快照差，不归每次伤害来源 |
| `api-ambush01-missed-threat-31m` | api_vision / verified_failure | 漏看左柱红色威胁标、31m误读3m；observe没有战斗启动，ambush02双look亦未执行 |
| `nav-ambush03-look-stairs` | navigation / verified_success | 单look(-900,-100)0.4秒执行并释放，后图已朝白台阶、仍31m/HP6304 |
| `nav-ambush-up01-w1-region-hp4758` | navigation / verified_success | 实际W1秒，非task中的1.8秒；后图“已到达任务区域”、HP4758、台阶顶左开口活兽；只验局部上楼/定位，API预期无伤未实现 |
| `bgi-ambush-main-once-zero-error-stop` | bgi_handoff / verified_failure | lead基于up01 exact after图请求，1次0，约123秒后stopped=true但outcome=error，复苏界面/神像传送失败；无第二次0，无BGI胜利验收 |
| `evidence-ambush-find-relic-map-boundary` | evidence_attribution / verified_success | 被动图已是“寻找「圣物」87m”；稍后世界地图仅是末态界面，不证明复活/传送成功或世界任务完成 |

crystal03 的[原始动作](../../artifacts/director-20261207/game-crystal-03/proposal/motor.jsonl)第 1–12 行为 executed，第 13 行为 interrupted；[整批拒绝](../../artifacts/director-20261207/game-crystal-03/proposal/motor.motor-stop.json)第 2–18、87–98 行与[后图](../../artifacts/director-20261207/game-crystal-03/proposal/after-motor.png)支持真实数量、Space 未发送及缺口前位置。crystal04 的 task 回顾写“16批已上行”有误，不能作为执行统计；本轮将监督文本错误与 Lumine 实际动作分开记录。旧 `model-framegoal-task-fix-pending` 保留 ID、状态为 unverified，只限泛化效果仍未验证，不再声称 crystal03 未审阅。

[gap-look03原图](../../artifacts/director-20261207/game-gap-look-03/current.png)SHA256 `b6eae668e2383ce62f706a730243351c10220d28d4bbb291fb1cf22c4e071f99` 的上方缺口已见兽形局部和红标；[ambush01原图](../../artifacts/director-20261207/game-ambush-01/current.png)为31m、HP6304且左柱有红标。API描述分别写“无敌”和“3m/无红标”，保存为反例；lead纠正与KB离线复核各自归因。[ambush03后图](../../artifacts/director-20261207/game-ambush-03/proposal/direct-evidence/after.png)验证镜头朝台阶；[up01后图](../../artifacts/director-20261207/game-ambush-up-01/proposal/direct-evidence/after.png)SHA256 `b3ecf08ac6a5301f5ab748342739c664d6777ed73d04561787a8f76132798fb7` 验区域提示、HP4758和约x518,y156的黄头灰身活兽。

BGI 的[main_agent请求](../../artifacts/director-20261207/game-ambush-bgi-01/main-request.json)绑定上述 exact after 图，不是 API combat 或 Lumine Zero。主代理确认终态后，KB才读取[保存的BGI回执](../../artifacts/lumine2-photo-event-20261205/main-ambush-20261207-01.bgi.json)：第8–28行为单次启动与parser.error/stopped，05:55:32.594→05:57:35.913约123秒，第39–69行保存神像传送失败、复苏界面和任务结束；没有读取/改写BGI原始活日志，也未改任何receipt。[被动图](../../artifacts/director-20261207/game-ambush-bgi-01/passive-task-find-relic.png)已显示“寻找「圣物」87m”，[post-ambush图](../../artifacts/director-20261207/game-post-ambush-01/current.png)为世界地图；任务推进、BGI异常停止、角色恢复待核分别记录。**本轮已结束，非pending；没有BGI胜利、神像传送成功或世界任务完成验收。**

可只读查询：

```powershell
python -m uga.director_kb search --query "venv启动器 PID 父门禁" --tag ownership
python -m uga.director_kb search --query "6批 58m 54m" --tag navigation --tag api
python -m uga.director_kb get --id api-vision-two-probes-bounded
```

## 2026-12-07 主代理复苏、补血与 DPI 边界

本次追加8个ID，前78条原文不变；本轮菜单回执均为 `source=main_agent_menu_intervention`，没有API/Lumine/BGI复苏补血成果。见[追加快照](director-update-recovery-20261207.jsonl)与[证据/库存台账](recovery-evidence-audit-20261207.json)：

| ID | 分类 / 状态 | 核实范围 |
|---|---|---|
| `ui-main-revive03-physical-confirm` | ui_popup / verified_success | 物理像素上下文确认后瑞希复苏窗口关闭、槽位出现极低绿条；后续面板见其存活，尚非满血 |
| `ui-heal05-quantity-clicks-no-change` | ui_popup / verified_failure | 数量加号点2次且completed=true，前后数量仍1/库存122，未设置成3 |
| `ui-heal09-fullhp-cancel-no-eighth` | ui_popup / verified_success | 第3次同位确认进入满血继续使用弹窗；heal10取消，库存仍117，没有追加第8份 |
| `evidence-heal-food-seven-main-only` | evidence_attribution / verified_success | 鸡肉122→115共7份，瑞希3、奥黛塔2、万叶2，七七0；复苏煎蛋另计 |
| `ui-heal-green-vs-yellow-preview` | ui_popup / verified_success | 黄色是下一份预览；heal12万叶绿色约六成，heal13才四人完整绿条 |
| `control-revive02-dpi-zero-input-block` | control_ownership / verified_failure | 初始client_size_changed处input_sent=false/completed=false；逻辑853×480/物理1280×720诊断归lead后续核验 |
| `control-click-physical-dpi-preserved-guards` | control_ownership / verified_success | 源码与测试确认统一physical_pixels且保留真实resize/move拒绝；既有08日志204项OK仅为离线回归 |
| `evidence-heal13-four-full-heal15-20353` | evidence_attribution / verified_success | heal13四人满绿、heal15主角色20353/20353，仍寻找「圣物」100m，不是世界任务完成 |

[revive02原始回执](../../artifacts/director-20261207/game-revive-02/receipt.json)第16–24、37–49行仅直接证明 `client_size_changed`、零输入和释放；逻辑853×480的诊断来自lead后续review，不冒充KB进行了新实机测量。[revive03确认后图](../../artifacts/director-20261207/game-revive-03/confirm/after.png)SHA256 `a00132cbefd85701f2a2c7e219ac8531921063640519d03027df3cea0683db47` 与食品面板支持瑞希复苏；底部4758/20353是奥黛塔，不能抄成瑞希血量，也没有独立煎蛋9→8库存实拍。

[数量后图](../../artifacts/director-20261207/game-heal-05/quantity/after.png)仍为1；[heal09弹窗](../../artifacts/director-20261207/game-heal-09/after.png)及[heal10取消后图](../../artifacts/director-20261207/game-heal-10/after.png)支持3点击只消耗2份。完整食品台账是122→121（瑞希1）→119（瑞希2）→117（奥黛塔2）→116（万叶1）→115（万叶1），合计7。[heal13面板](../../artifacts/director-20261207/game-heal-13/after.png)SHA256 `c825910e71d129719185ce822860d82fba84f63ea9ccfca071707be3bf442b17` 四人完整绿条，[heal15世界图](../../artifacts/director-20261207/game-heal-15/after.png)SHA256 `db9bd4b2fc471fac5e85de30625932e2840c022ca63043f0d50e4a8cea21271f` 主角色20353/20353、任务寻找「圣物」100m；恢复成功不证明神像传送成功或任务完成。

DPI修复归dpi-click-fix、lead审查，本KB仅读[源码](../../uga/director_external.py)第220–256行与[测试](../../tests/test_director_external.py)第606–690行：GetClientRect和ClientToScreen同处physical_pixels；capture后真实尺寸改变须在移鼠前零输入拒绝，移鼠后真实resize/move须在mouse-down前拒绝，后一类input_sent可为true但无mouse事件。已有[integration-tests-08.log](../../artifacts/director-20261207/integration-tests-08.log)第28–31行四个DPI测试ok、第207–209行204项/1.091s/OK；不放宽真实窗口变化边界，不把204PASS当204次游戏成功。

## 2026-12-07 岸线截至14：19候选合并11条

本次只合并[岸线只读审阅报告](../../artifacts/director-20261207/shore-evidence-review/evidence-review.md)中的19候选，原报告和源证据保持原字节。既有86条及其ID不改，新增11条；逐项候选ID→最终KB ID与同义合并理由见[映射文件](../../artifacts/director-20261207/shore-kb-merge-20261207/candidate-mapping.json)和[岸线审计](shore-evidence-audit-20261207.json)。新的合并审计目录不含游戏/API执行。

| 新ID | 状态 | 已纳入范围 |
|---|---|---|
| `evidence-shore-controls-d1-not16` | verified_success | 04实际D1秒非expected1.6；10实际S0.5秒非任务S1秒，成功仅指控制事实核对 |
| `nav-shore-camera-no-exit-proof` | verified_failure | 05两look各0.4秒，06/07各0.3秒；recover01..03与lead中键均未验证可走出口 |
| `api-shore-water-companion-entity-misreads` | verified_failure | 01随行物误称拾取、08/13漏水、08角色误称Lumine2、14圣物误读星物；纠正归lead |
| `nav-shore-direct-four-bounded-steps` | verified_success | 03 A0.8：100→102；04 D1：102→100；08 D0.4：100→100；13 W0.6：94→92，均限对应干岩后图 |
| `nav-shore09-12executed-100-106` | verified_failure | 真12批，100→106m，干岩面岩壁，未验证脱困/出口 |
| `model-shore09-11-story-climb-drift` | verified_failure | 风龙泪滴/神像/奥塔碑叙述及滑翔攀爬计划仅为模型输出，不计游戏事实或已执行动作 |
| `nav-shore11-20executed-106-94` | verified_success | 真20批，106→94m，仍干岸/蓝色灌木，只核局部进展 |
| `control-shore02-12-rejection-evidence-gap` | unverified | 02过期、12的0.55<0.6拒绝由lead报告；缺原始拒绝文本，不补造精确零输入证明 |
| `nav-shore14-dry-shore-water-failure` | verified_failure | 12批后已浅水，帧0012潮湿91m、最终90m；干岸约束失败，不推断游泳/溺亡 |
| `motor-shore14-lmb-whole-batch-withheld` | verified_failure | 第13候选批LMB违规，整批拒绝且W未筛出发送；guard/cleanup/release成功单独描述 |
| `evidence-shore14-44executed-cutoff` | verified_success | 09/11/14合计44 executed+1 interrupted；最终寻找圣物90m，未验任务结算 |

**本组末态为历史快照，不能当实时位置。** shore14的25只是预算，真实12 executed+1 interrupted；最后整批`raw_input_sent=false`不抹去先前已发生移动和入水。controller16508清理释放、launcher24120/子进程退出0、`ownership_known=true`都已保存，执行回执仍`success_verified=false`。树状物外观和模型想攻击水晶枝不足以证明真实敌情或BGI已启动；本组没有新的BGI启动证据。当前出场角色20353/20353不能替代全队面板。

API host在**每次propose前自动search/render**，应把“沿岸、漏水、浅水、镜头遮挡、禁止攻击”等实际观察纳入查询；检索命中不等于当前图已核实。API可用`action=consult`的`task`填写如“shore14 干岸 浅水 LMB整批拒绝 44executed”，host只读返回带状态、条件、归因及证据的上下文，最多追加两轮。这里说明使用合同，没有新调用API或宣称已发生真实consult。

```powershell
python -m uga.director_kb search --query "shore14 干岸 浅水" --tag shore --limit 6
python -m uga.director_kb search --query "右侧水面 角色Lumine2" --tag api --tag shore
python -m uga.director_kb get --id control-shore02-12-rejection-evidence-gap --json
```

## 2026-12-07 后段岸线、攀爬与地图：97→105

[新raw update](director-update-climb-map-20261207.jsonl)为13条完整最终记录快照：8新增、5现有ID无损增补；运行时不单独加载。[源证据/候选映射审计](climb-map-evidence-audit-20261207.json)、[独立审查](../../artifacts/director-20261207/climb-map-evidence-review/evidence-review.md)与[合并报告](../../artifacts/director-20261207/climb-map-kb-merge-20261207/merge-report.md)保留全部27原子候选的去向；LATE-C14/C15只作审计元数据。

| 正式ID | 状态 | 本次操作/边界 |
|---|---|---|
| `control-shore-wading-climb-scope` | verified_success | 新增；浅水与普通攀爬许可按当轮明确授权判断，历史禁令失败保留。 |
| `evidence-shore-controls-d1-not16` | verified_success | 增补；以receipt中的实际控制计动作：shore20一次look、27 A0.2s、climb02只有look。 |
| `nav-shore-camera-no-exit-proof` | verified_failure | 增补；多次look与中键可改变或恢复局部视角，仍须单验出口或顶部。 |
| `nav-shore21-29-local-route-unverified` | verified_failure | 新增；shore21真实20批终图遮挡、29真实12批干岸局部移动，都未验证出口。 |
| `model-shore30-false-milestone-no-executed` | verified_failure | 新增；shore30首候选批因milestone全批中断，0 executed+1 interrupted，自述已移动无执行支持。 |
| `control-shore02-12-rejection-evidence-gap` | unverified | 增补；区分提案字段、保存审批错误、主监督后续拒绝报告与真实执行回执。 |
| `nav-main-shore-climb-bounded-recovery` | verified_success | 新增；主监督direct能产生局部涉水、起攀、横移和下退；只验局部状态，完整路线仍未证。 |
| `api-shore-water-companion-entity-misreads` | verified_failure | 增补；HP20353/20353不是攀爬体力；黄色弧无数值，角色与模型名也须分清。 |
| `nav-climb04-obstruction-stop-failure` | verified_failure | 新增；climb04键盘仅W的20批确执行；自述遇阻后未按停条件停，终图85m无平台。 |
| `model-climb05-w-only-A-companion-drift` | verified_failure | 新增；climb05“仅W”任务实际22批带A且改追风神瞳，40批后仍85m。 |
| `ui-map-click-failed-main-m-open` | verified_success | 新增；HUD点击完成未开图，历史单次M成功开地下地图；m白名单只作当前代码快照。 |
| `nav-map-zoom-observe-route-unverified` | unverified | 新增；地图放大和图上相对位置可核，未验证进入任务桥的世界路线。 |
| `teleport-map-pin-not-confirmation` | verified_failure | 增补；任务详情、锚点可传、确认加载、后续落点须分步验收；本次落点为主监督辅助。 |

climb05的40 executed中22批带A、122/240动作片段含A并追错误风神瞳，climb04自述遇阻后继续；提示禁止不等于实际遵从。旧LATE-C04“Lumine只执行短目标”已纠正为存在机关/宝箱漂移。climb09只有后续task报告拒绝，没有原始异常证明；相关门禁仍unverified。HP20353不是体力，体力黄弧不写精确百分比。

主监督M/点选/中键/direct各归主监督，API提案、本地执行和Lumine motor分开。map01点击完成但未开图，02 M后开图；05任务详情/奖励预览、06锚点可用按钮、确认加载、后来163m落点分验。地图图形不证高度/入口/连通；奖励预览不证已领奖，落点不证任务完成。**163m是本审查历史截止，lead继续主线的当前状态必须另取新鲜观察；road01及以后/recenter05未在本轮独审入库。**

```powershell
python -m uga.director_kb search --query "climb05 仅W A 风神瞳 40executed" --tag climb --tag motor
python -m uga.director_kb search --query "climb09 0.55 拒绝 原始日志缺口" --tag ownership
python -m uga.director_kb search --query "M 地图 点击失败" --tag map --tag main_agent
python -m uga.director_kb get --id teleport-map-pin-not-confirmation --json
```

一项既有历史源码引用需单列：原`nav-crystal03-task-prefix-12executed`保存的[director源码](../../uga/director.py)整文件SHA为fe041cf5…，lead此前修改第349行提示后现为4807333d…；本整合前已发生，且本次源码未写。旧记录/旧SHA保留，不冒称当前字节匹配；[精确历史SHA说明](../../artifacts/director-20261207/climb-map-kb-merge-20261207/historical-source-hash-note.json)列出完整前后值与既存审计证明。新增/增补源证据SHA均须当前匹配。

## 2026-12-07 道路至室内：105→112

[19条raw快照](director-update-road-room-20261207.jsonl)是7新增+12最终增补的追溯副本，不另作运行时数据源；[正式映射/证据审计](road-room-evidence-audit-20261207.json)、[原审阅](../../artifacts/director-20261207/road-room-evidence-review/evidence-review.md)、[独立方案](../../artifacts/director-20261207/road-room-kb-plan/merge-plan.md)与[合并报告](../../artifacts/director-20261207/road-room-kb-merge-20261207/merge-report.md)保留原28候选和修订边界。

保存七点：01/03/08实际worker提示未显列RMB/Shift，10起才显列；07根仅W、API转交弱化与7个D片段分列，局部推进不等于遵从；11/19跳墙/传送thought与实际S/D/S/A/W不符；10/22追箱技能仍未达目标、26首Alt全挡0 executed；24过期仅后续task报告保持unverified，17 HTTP200却required_fields只取原错误字段；27/31主监督预设、28/30API缩短、room01有限选原语与lead非人类用户如实归因；room03仅蓝色多尖星/环纹可见，不固化尖数或攻略/机关/圣物身份。地图平面不证层高，星纹可见与攻略未核分别保留局部成功/未知。

本组九motor146 executed+6 interrupted、23 direct与主监督两M/中键3回执分开。161 saved BGI stopped只为历史记录，不替代新状态。room03 44m不可覆盖主线新鲜位置，room04以后不提炼。

人类可按分类或如下命令查阅；API仍每次propose自动search/render，`consult`平铺11字段的task放查询、最多两轮，只返回有界状态/条件/归因/证据，不发送游戏输入、不当作实战学习或自主定位成功。

```powershell
python -m uga.director_kb search --query "road24 过期 只有报告" --tag ownership
python -m uga.director_kb search --query "road07 仅W D 约束转交" --tag hallucination
python -m uga.director_kb search --query "room03 蓝色星纹 身份未知" --tag puzzle
python -m uga.director_kb get --id nav-road-room-bounded-direct-local-stages --json
```

历史SHA补记：旧director.py整文件引用仍保留旧值；root在合并前给[主监督菜单helper](../../artifacts/director-20261207/main_ui_once.py)加v，旧m代码快照的3处历史引用也保留原SHA。两种均合并前已存在；本次未写源码/helper。不能以此否定原菜单receipt或冒称全部历史SHA当前匹配；本次追加证据均逐一核当前字节，见[哈希验证](../../artifacts/director-20261207/road-room-kb-merge-20261207/evidence-hashes.json)。

## 重建与离线验证

在项目根运行：

```powershell
python -B scripts/build_director_kb.py
python -B -m unittest discover -s tests -p test_director_kb.py -v
```

[构建脚本](../../scripts/build_director_kb.py) 只枚举允许范围：`docs/**/*.md`、根 `UGA*.md` / 发行说明 / 发布说明 / release / CHANGELOG Markdown、`artifacts/**/*.md`。扫描进入目录前排除隐藏目录、第三方、模型、venv、vendor、references、凭据目录和符号链接/Windows junction；不访问 `.private` 或任何凭据，不联网、不调用桌面。它重建来源目录和覆盖清单，**保留人工维护的 lessons 原文**；构建时校验 lessons 必填字段、ID、状态、confidence、真实证据存在和文本行号范围。`.md/.txt/.json/.jsonl/.log/.py` 可作带行号的文本证据，源码只读不执行，目录编目仍限上述Markdown范围。它不会自动把文档里的目标提炼成成功。

人工追加 lesson 时先读真实证据并归因，再更新 [entries.jsonl](entries.jsonl)、重建索引与覆盖清单。Markdown 改动可能使旧行号漂移；重建会校验范围，但不能自动证明语义没变，仍需人工核对引用内容。哈希与修改时间供检查快照陈旧性，不能充当人工审核或抗篡改认证。

[单元测试](../../tests/test_director_kb.py) 当前 17 项覆盖中文检索、AND 标签、source_document 全文命中、根目录语义、CLI、长度上限、只读行为、范围目录覆盖、排除策略、非法/缺失证据拒绝、构建重现性及关键归因。测试只使用临时目录/本地已有数据，不发桌面输入、网络请求或模型调用；测试数不代表实机成功次数。
