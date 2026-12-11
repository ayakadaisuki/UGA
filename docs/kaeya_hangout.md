# 凯亚邀约第一幕《鬼话与甜酒》：五结局分歧表

这份[路线数据](../data/kaeya_hangout.json)回答的是：**已选定一个结局，当前对话该选哪句话？** 它不是全程寻路脚本，也不记录某个账号的进度。核验日期为 **2026-11-29**，未运行游戏或 BetterGI。

## 从哪里分开

粗体是 BGI 0.67.0 真正用于识别选项的**原文片段**，不代表按钮全文。中列按从头推进的顺序排列；如果右列节点已解锁，可以直接从那里重新开始。

| 结局 | 从头路线（粗体为完整 BGI 关键词） | 最近可尝试的分歧节点 |
|---|---|---|
| 1 问题 | 奥摩斯港选**凯亚对演出感兴趣吗**，随后走演出线「舞台」。 | 他乡友 |
| 2 不系之舟 | **刚刚说到哪了** → **不可以为了一己私欲花费公款** → **我可以陪凯亚一起放松**，前往蒙德教堂广场。 | 纪念品 |
| 3 温暖的葡萄 | **刚刚说到哪了** → **不可以为了一己私欲花费公款** → **我可以帮凯亚一起送纪念品** → **明天去吧**；次日去晨曦酒庄，走「酒之香」。 | 归家 |
| 4 我们的太阳 | 前三个关键词与结局 3 相同，最后改选**后天去吧**。 | 归家 |
| 5 线人或是朋友 | **刚刚说到哪了** → **我带凯亚去没去过的地方玩吧**，从奥摩斯港转入璃月路线，不走蒙德送礼线。 | 久别重逢 |

**补结局 4：** 在剧情概览中确认「归家」可选，再从该节点开始。在蒙德骑士团办公室外和凯亚商量去酒庄的日期，选「后天去吧」，不是「明天去吧」。按任务指引把**游戏内日期**调到两天后，去晨曦酒庄门口找凯亚，再进酒庄跟随「家之味」。不能把按了「后天」当作已完成结局。

**补结局 5：** 选已解锁的「久别重逢」，在须弥奥摩斯港向凯亚提议去没去过的地方。到璃月港后跟随「行处春风飞鸟羽」「旧人情」「赌徒们」；与吴船长谈过后，按游戏要求等到次日。到了赌局才看手势：摸下巴提示正面，扶额提示反面；攻略记载三轮为**正面、正面、反面**。继续「海钓」直到结局卡。硬币不是第六个结局，也不是 BGI 资产中的关键词。

## 代理字段和用法

输入是 UTF-8、标准 JSON。读取 `schema_version == 1`，用 `endings[].id`（`kaeya-1`…`kaeya-5`）或 `name` 找目标。不要依赖数组下标推断点击位置。

| 字段 | 含义 |
|---|---|
| `endings[].source_key`, `bgi_keywords` | 0.67.0 的原始键与该键的**整个有序数组**，未添加攻略中的普通对话或谜题。 |
| `endings[].decisions` | 从头经历的分歧选项 ID。不同结局共享前缀是正常的；每个 ID 都指向 `branches`。 |
| `branches[id].node`, `place`, `visible_text` | 识别剧情上下文的节点、地点和攻略记载的显示文本（标点已普通化，不保证逐字还原当前客户端）。 |
| `branches[id].keywords`, `source`, `display_source` | 前者是 BGI 片段列表，后两者分别标明关键词与显示文案来源。 |
| `resume_node`, `resume_decision` | 目标路线最后一个决定性分歧节点和选项 ID。**仅在已解锁且路径可见时**从这里开始，不能跳过尚未解锁的前置。 |
| `strategy`, `follow_up`, `guide_sources` | 攻略层的说明、后续流程与来源。`kind` 为 `quest`、`game_time` 或 `puzzle`；`after_game_days` 是相对于当步剧情的游戏内天数；`round_answers` 只对 `context` 指定的小游戏有效。 |
| `sources`, `verified_on`, `limitations` | 来源类别、固定版本、链接、核验日期及使用边界。本机原始文件路径仅用于审计，不是运行依赖。 |

```python
import json
from pathlib import Path

spec = json.loads(Path("data/kaeya_hangout.json").read_text(encoding="utf-8"))
route = next(e for e in spec["endings"] if e["id"] == "kaeya-4")
branch = spec["branches"][route["resume_decision"]]
assert (branch["node"], branch["keywords"]) == ("归家", ["后天去吧"])
```

识别时只比较**当前可见的对话候选**，而非字幕、历史文字或攻略摘要。分歧词未命中、候选有歧义或不在目标节点时，不猜按键序号。BGI 本身对已选/未选项一起做 OCR，规范化空白与标点后做子串匹配；精确匹配优先，然后取较长关键词、位置较高的选项。未命中时原版会选未点过的选项或列表第一项；本数据**不建议目标导向代理沿用该回退**。结局是否完成需单独读目标结局卡或旅程记录，不以分歧词耗尽为依据。

## 证据与边界

- **一手资源**：[本机 BGI 邀约资产：19–42](<F:/BetterGI/GameTask/AutoSkip/Assets/hangout.json#L19-L42>) 与[上游固定提交的同一资产](https://github.com/babalae/better-genshin-impact/blob/6c222e1f1d0b8a6c7a1321cebee6fc626920c932/BetterGenshinImpact/GameTask/AutoSkip/Assets/hangout.json#L19-L42)逐字节相同，Git blob `81cb78b31b6a53f8c7ae6db526843599b78482f1`。本机程序产品版本与[上游 0.67.0 发布版](https://github.com/babalae/better-genshin-impact/releases/tag/0.67.0)一致，发布时间 2026-11-09 UTC。运行语义核自[同版本的 C# 对话选择实现：432–565](https://github.com/babalae/better-genshin-impact/blob/6c222e1f1d0b8a6c7a1321cebee6fc626920c932/BetterGenshinImpact/GameTask/AutoSkip/AutoSkipTrigger.cs#L432-L565)，不是七圣召唤角色邀约或社区 JS 脚本。
- **版本差异**：[2026-11-15 的上游改动](https://github.com/babalae/better-genshin-impact/commit/1e37823c7901a48198a88b6bfeca486346cad5ab)把结局移至角色对象下；五条凯亚关键词数组未变。主数据保留 0.67.0 的原始扁平键，不声称这是最新版。
- **攻略旁证**：[游侠网全结局攻略，2023-07-26](https://gl.ali213.net/html/2023-7/1108159.html)与[九游转载的 139 游戏网攻略，2023-07-27](https://www.9game.cn/yuanshen/8431561.html)用于交叉核对节点、地图、日期与抛币，不属于 BGI 对话代码。前者对起点同时写作「他乡友」与「他乡客」，后者将最初剧情线明确写为「他乡友」；表中采用后者并提供奥摩斯港和原始选项片段用于辨认。
- **未验证**：当前账号的已解锁节点、实际游戏内钟点范围、不同语言/版本的选项全文、各步截图坐标以及端到端完成情况。两个攻略均对应原神 3.8；若任务栏与攻略冲突，以当前游戏显示为准。攻略插图或成就措辞不作为自动选择的依据。

离线数据测试（只读本仓数据，不联网、不读游戏进程）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_kaeya_data.py -v
```
