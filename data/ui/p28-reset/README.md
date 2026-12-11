# P28 神像复位模板

这些小图来自本机游戏客户端，不是对屏幕固定位置盲点：

- [gorge.png](gorge.png)：从[初始地图](../../../artifacts/p28-navigation/reset-map.png)裁出的谒圣山峡局部地形。相对该地形的点才是本次选取的神像。
- [choice.png](choice.png)：多个标记重叠时，匹配[实际选项](../../../artifacts/p28-navigation/reset-options.png)里的“七天神像-冰”，而非其下面的营地。
- [panel.png](panel.png) 和 [transfer.png](transfer.png)：同一张[详情面板](../../../artifacts/p28-navigation/reset-panel.png)上的神像名称、地区与传送按钮，在点击前同时核验。

仅支持测试过的简体中文 16:9 HUD 和当时的大地图缩放。分辨率按比例归一，地图不符就拒绝。模板可被其他版本的游戏 UI 变化淘汰。更新模板后必须重新跑正反例及实机复位，不把点击当成传送成功。
