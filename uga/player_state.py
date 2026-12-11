"""BGI-inspired programmatic player posture & HUD state recognizer for UGA.

Deterministically classifies Genshin Impact character posture from the bottom-right
action keycap strip so the LLM never mistakes wall-climbing (``X + Space``) for
gliding (``Space`` only) or ground movement (``E + Q``).
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .observation import inspect_hud
from .teleport_tool import is_map_open


def _white_ratio(rgb: np.ndarray, box: tuple[float, float, float, float]) -> float:
    h, w, _ = rgb.shape
    x1, y1 = int(w * box[0]), int(h * box[1])
    x2, y2 = int(w * box[2]), int(h * box[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    return float(((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 45)).mean())


def detect_player_state(image: Image.Image, *, hud: dict | None = None, rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Programmatically identify player posture and UI state (BGI-style).

    Returns one of:
    - ``device_aim``: refractor-mirror aiming view (no HP bar, bright Space return pill bottom-right)
    - ``climbing``: wall-climbing (bottom-right shows ``[X]`` drop + ``[Space]`` jump, no ``[Q]``)
    - ``gliding``: mid-air wind-gliding (bottom-right shows ``[Space]`` only, no ``[X]`` and no ``[Q]``)
    - ``on_ground``: standing/walking/sprinting on ground (bottom-right shows ``[E]`` + ``[Q]``)
    - ``map``: full-screen map is open
    - ``ui_or_cutscene``: dialog, revive popup, menu, or cutscene (no world bottom HP bar)
    """
    hud = hud if hud is not None else inspect_hud(image)
    rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    if not hud.get("hp_bar_present"):
        # Mirror aiming view keeps the scene but hides the HUD; the only control is
        # the wide Space return pill at the bottom-right (the map's F pill is dimmer).
        h, w, _ = rgb.shape
        x1, y1 = int(w * 0.925), int(h * 0.945)
        x2, y2 = int(w * 0.985), int(h * 0.99)
        roi = rgb[y1:y2, x1:x2]
        pill = 0.0
        if roi.size:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
            pill = float(((hsv_roi[:, :, 2] >= 200) & (hsv_roi[:, :, 1] <= 45)).mean())
        if pill >= 0.22:
            return {
                "state": "device_aim",
                "label_zh": "机关瞄准视角",
                "map_info": {"open": False},
                "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False},
                "signals": {"space_pill": round(pill, 3)},
                "guidance": (
                    "程序识别当前为「折光机关瞄准/操控视角」（无HP条，右下仅 Space 返回键帽）！"
                    "禁止再按 F/T/X（不会有反应）！用 look(dx,dy) 微调光束方向；"
                    "若光束已连通或需要退出，长按 key_tap(key=\"space\", ms=1000) 退出机关视角回到大世界。"
                ),
            }

    m_info = is_map_open(image, hud=hud, rgb=rgb)
    if m_info.get("open"):
        return {
            "state": "map",
            "label_zh": "地图界面",
            "map_info": m_info,
            "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False},
            "signals": {},
            "guidance": (
                "当前为「地图界面」：想传送直接调用工具 {\"k\":\"teleport_waypoint\",\"target\":\"nearest_quest\"}"
                "（或 ruins_upper_bridge / new_kijie_city），想回血复活调用 {\"k\":\"teleport_statue_heal\"}；"
                "仅确定不传送想返回大世界时按一次 Esc。"
            ),
        }

    if not hud.get("hp_bar_present"):
        return {
            "state": "ui_or_cutscene",
            "label_zh": "弹窗/菜单/过场",
            "map_info": m_info,
            "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False},
            "signals": {},
            "guidance": "当前非大世界操控画面（可能为对话、复活/道具弹窗、菜单或过场），请按画面元素点击或按 Space/Esc 处理。",
        }

    x_cap = _white_ratio(rgb, (0.828, 0.948, 0.850, 0.978))
    x_icon = _white_ratio(rgb, (0.822, 0.892, 0.854, 0.945))
    space_cap_r = _white_ratio(rgb, (0.903, 0.948, 0.912, 0.978))
    q_cap = _white_ratio(rgb, (0.936, 0.948, 0.956, 0.978))

    signals = {
        "x_cap": round(x_cap, 3),
        "x_icon": round(x_icon, 3),
        "space_cap_r": round(space_cap_r, 3),
        "q_cap": round(q_cap, 3),
    }

    if x_cap >= 0.25 and space_cap_r >= 0.25 and q_cap < 0.15:
        state = "climbing"
        label_zh = "攀爬中(贴墙)"
        guidance = (
            "程序精确识别角色当前为「攀爬中(贴墙)」！严禁误判为滑翔、严禁输出 glide_steer 或 jump_glide！"
            "若需脱离墙面，请先 key_tap(key=\"x\",ms=80) 松手落地，再 look(dx=550,dy=0) 转视角环顾找路！"
        )
    elif x_cap < 0.15 and space_cap_r >= 0.25 and q_cap < 0.15:
        state = "gliding"
        label_zh = "滑翔中(空中)"
        guidance = "程序精确识别角色当前为「滑翔中(空中)」，可用 glide_steer 调整方向，或按一次 space 落地。"
    elif q_cap >= 0.15 and x_cap < 0.15:
        state = "on_ground"
        label_zh = "地面正常"
        guidance = "程序精确识别角色当前为「地面正常」（非攀爬、非滑翔），严禁在地面输出 glide_steer！请使用 walk / look / jump_glide 移动。"
    else:
        state = "on_ground"
        label_zh = "大世界操控"
        guidance = "当前处于大世界操控状态，请结合画面决定移动或工具调用。"

    return {
        "state": state,
        "label_zh": label_zh,
        "map_info": m_info,
        "party_health": None,
        "signals": signals,
        "guidance": guidance,
    }
