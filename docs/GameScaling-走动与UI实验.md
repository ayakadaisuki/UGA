# 用本地 GameScaling 跑第一轮走动与 UI 实验

本实验有两条入口：**GameWorld #18** 用现成的第一人称方块世界做闭环，有角色坐标和快捷栏读回来验收；**Windows 窗口**把经过筛选的模型意图映射到已有 UGA 控件，默认只预演。两者都不需要云端模型或账号；只有显式启用的 Windows 执行模式会操作绑定的前台窗口。窗口实测只用于规则明确允许的环境。

## A. 可复跑的三维沙盒（推荐先跑）

本机已备好模型、模板、运行时、游戏资产和隔离的 Python 环境。从项目根目录打开两个 PowerShell：

```powershell
# 终端 1：启动模型。结束后在这个终端 Ctrl+C。
.\scripts\start-gamescaling.ps1
```

```powershell
# 终端 2：新建无头浏览器临时配置，不会向 Windows 桌面发键。
.\tools\gameworld-venv\Scripts\python.exe -B -m uga.gs_gameworld `
  --browser 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe' `
  --seed 42 --walk-steps 6 --hotbar-steps 8 --inventory-steps 1 `
  --temperature 1 --reasoning --inspect-new-slots
```

程序打印输出目录。每块动作有独立的动作前后 PNG；`report.json` 记载场景、真实完成边界、获准状态、输入回执、公开游戏状态回读和效果判据。拒绝的提议不会发键，不生成“执行后”证据；共用的键在相邻时隙间保持，模型思考期间不跨块按住。最多 30 块，默认 120 秒，可 Ctrl+C。哪怕输入回执成功，水平位移不足 0.05 格也不记作一次走动。快捷栏须游戏 API 的槽位和屏幕高亮一致且有切换；背包须观察到可识别的世界/背包转场。人物坐标不提供给模型。自由走动时模型看截图与近期已执行动作；上例的 `--inspect-new-slots` 是**辅助探索**：快捷栏阶段由程序剔除已由高亮和游戏状态共同核实的格子，让模型在剩余格子和等待间选择。更换候选时清空短历史。它不是原始模型自行发现键位。去掉 `--inspect-new-slots` 可测原始输出；用 `--constrained-ui` 替代可测有候选、无去重记忆的对照。`--reasoning` 只作用于无约束阶段。详见[本机实测记录](../artifacts/gs-20261129/实验记录.md)。

本机少量依赖是为这条窄实验路径安装的，不是安装了完整官方评测环境。其他机器需先恢复[预检清单](../artifacts/prep-20261129/preflight-manifest.json)里的模型与参考目录，再准备：

```powershell
py -3.11 -m venv tools/gameworld-venv
.\tools\gameworld-venv\Scripts\python.exe -m pip install playwright==1.45.0 Pillow==12.2.0
git clone --depth 1 --filter=blob:none --sparse https://github.com/gameworld-project/GameWorld-Games.git references/GameWorld-Games
git -C references/GameWorld-Games fetch --depth 1 origin e5ddb16df85b91a1d17bb0577621cc7c5e65d738
git -C references/GameWorld-Games checkout --detach e5ddb16df85b91a1d17bb0577621cc7c5e65d738
git -C references/GameWorld-Games sparse-checkout set benchmark/18_minecraft-clone-glm
```

也可以在实验环境内执行 `python -m playwright install chromium`，之后省去 `--browser`。不要把浏览器安装到原项目的 `.venv` 中。实验的网页用本地文件拦截供给，不对外开游戏端口；不访问已有浏览器资料或在线存档。资产按原目录取得，不随 UGA 分发；见[该游戏权利说明](../references/GameWorld-Games/benchmark/18_minecraft-clone-glm/RIGHTS.md)。

## B. 用旧游戏帧预演／接入允许自动化的窗口

先从已标定的原神旧帧回放一条，不会发送输入。用 `--mode inspect` 可检查有锚点的菜单／活动／角色入口。模型输出不匹配当前可见入口会拒绝；校准参考图能匹配本身不等于在新游戏版本上有效。

```powershell
.\.venv\Scripts\python.exe -B -m uga.gs_window --mode walk `
  --frame artifacts/observe-256indn_/observation.png --profile artifacts/locally-calibrated-ui.json
.\.venv\Scripts\python.exe -B -m uga.gs_window --mode inspect `
  --frame artifacts/cal-menu-acgw457s/observation.png --profile artifacts/locally-calibrated-ui.json
```

若是已获准的前台游戏，先运行 `python -m uga windows` 获取本轮的 `PID:0xHWND`。将 `--frame 文件` 换成 `--target 'PID:0xHWND'` 仍然只做预演。**确认场景、当前标定和许可都有效**后，才在 `--target` 模式追加 `--execute --seconds 30`。手动切回游戏；按住 F8 或切走即停止。不要同时启动其他输入程序。未知页面不给模型试点；画面过期、失焦或标定改变不给输入。此桥接只转译单一方向、跳跃、小幅横向转头或指定只读入口，不是六段任意键鼠复现；只读入口的数字是虚拟选择器，实际点击仍须匹配本地锚点。禁止任意坐标、聊天、购买、领取、战斗和自动主线。不连接、不操作任何没有显式选中的游戏窗口。

## 哪些部分属于官方，哪些是本地改动

- 使用 [GameScaling 官方仓库](https://github.com/THUSI-Lab/GameScaling/tree/8eb4789638f595dbb229a27055c7b38a67050c0f) 的系统提示结构、视觉帧与动作历史格式、六时隙动作协议和 GameWorld 暂停时钟；选自它的 [第 18 个游戏配置](../references/GameScaling/evaluation/bench_eval/gameworld/catalog/games/18_minecraft-clone-glm.yaml)。
- **不能报作官方成绩。** 正式基准是 Linux/vLLM、BF16、完整目录与计分器。这里用 Windows、llama.cpp b12843、第三方 Q8_0 加视觉投影器、Edge/Playwright 和自定义走动／只读 UI 目标；不跑采矿、计分或实时 5 Hz。未启用 WSL、未改系统功能，也未运行正式服主线。
- 当前服务实际将起止串各切为六个普通 token。请求不使用会剥掉结束串的 `stop=[action_end]`，必须从回应文本读到两个完整字面边界，并核对结束原因。省略结束串、截断、组数不对、非法键、超限转头或滚轮一律拒绝；不靠补标签提高解析率。
- 沙盒用两帧已执行历史，阶段切换清空，模型不传思考内容；窗口桥接不用推测历史。两种输入途径相互独立，不会在游戏环境失败时回退为操作桌面。
