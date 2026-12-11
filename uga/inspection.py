"""Vision-anchored UI profiles; the model only receives action IDs, never coordinates."""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path

from .actions import candidate_actions, run_action
from .movement import InputReceipt, MoveStatus

_MOTION = {"move_forward", "move_backward", "move_left", "move_right", "jump"}
_LOOK = {"look_left": -92, "look_right": 92}
_CLICK_IDS = {"click_events", "click_characters", "click_event_row", "click_talents", "close_panel"}
_PAGES = {"world", "menu", "events", "characters"}
_OPTIONS = {"wait": "Wait without input; use if scene is unclear.",
            "look_left": "Rotate the in-game camera left a little.",
            "look_right": "Rotate the in-game camera right a little.",
            "open_menu": "Open the primary game menu to discover activity and character pages.",
            "close_panel": "Go back one screen without confirming anything.",
            "click_events": "Click the verified Events/活动 button; inspect the event list, do not claim anything.",
            "click_characters": "Click the verified Characters/角色 button; inspect the character page.",
            "click_event_row": "Select the verified second row of the event list, only for viewing its preview.",
            "click_talents": "Click the verified Talents/天赋 tab, only to look at the list."}
_OPTIONS.update({row["id"]: row["description"] for row in candidate_actions() if row["id"] in _MOTION})


def _patch(frame, box):
    return tuple(frame.crop(box).convert("L").resize((24, 20)).get_flattened_data())


def _energy(data):
    mean = sum(data) / len(data)
    centered = tuple(value - mean for value in data)
    return centered, sqrt(sum(v * v for v in centered))


@dataclass(frozen=True)
class Anchor:
    box: tuple[int, int, int, int]
    centered: tuple[float, ...]
    norm: float
    threshold: float

    def matches(self, frame):
        values, norm = _energy(_patch(frame, self.box))
        return norm > 1 and sum(x * y for x, y in zip(values, self.centered, strict=True)) / (norm * self.norm) >= self.threshold


@dataclass(frozen=True)
class Button:
    x: int
    y: int
    anchor: Anchor


class UiProfile:
    def __init__(self, manifest: Path):
        from PIL import Image

        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.size = tuple(data["size"])
        if len(self.size) != 2 or not all(type(x) is int and 320 <= x <= 1152 for x in self.size):
            raise ValueError("invalid profile viewport")
        self.anchors = {}
        self.buttons = {}

        def anchor(reference, spec):
            *box, threshold = spec
            l, t, r, b = box
            if not (0 <= l < r <= self.size[0] and 0 <= t < b <= self.size[1]
                    and isfinite(threshold) and .45 <= threshold <= 1):
                raise ValueError("invalid anchor")
            values, norm = _energy(_patch(reference, tuple(box)))
            if norm < 12:
                raise ValueError("flat anchor is not a usable match")
            return Anchor(tuple(box), values, norm, threshold)

        for scene, spec in data["scenes"].items():
            if scene not in _PAGES or not 2 <= len(spec["anchors"]) <= 5:
                raise ValueError("unsupported scene or too few independent anchors")
            with Image.open(manifest.parent / spec["reference"], formats=["PNG"]) as original:
                if original.size != self.size:
                    raise ValueError("reference and viewport sizes differ")
                reference = original.convert("RGB")
            self.anchors[scene] = tuple(anchor(reference, spec2) for spec2 in spec["anchors"])
            group = {}
            for action_id, values in spec.get("buttons", {}).items():
                if action_id not in _CLICK_IDS or scene == "world":
                    raise ValueError("invalid inspect button")
                x, y, witness = values
                l, t, r, b, _ = witness
                if not l <= x < r or not t <= y < b:
                    raise ValueError("the click must be inside its own matched anchor")
                group[action_id] = Button(x, y, anchor(reference, witness))
            self.buttons[scene] = group

    def state(self, frame):
        if frame.size != self.size:
            return "unknown"
        hits = [scene for scene, anchors in self.anchors.items() if all(a.matches(frame) for a in anchors)]
        return hits[0] if len(hits) == 1 else "unknown"

    def candidates(self, frame):
        scene = self.state(frame)
        if scene == "world":
            ids = ("open_menu", "look_left", "look_right", *sorted(_MOTION), "wait")
        elif scene in self.anchors:
            group = self.buttons[scene]
            ids = tuple(key for key, button in group.items() if button.anchor.matches(frame)) + ("wait",)
            if scene == "menu" and "close_panel" not in group:
                ids += ("close_panel",)
        else:
            ids = ("wait",)
        return [{"id": action, "description": _OPTIONS[action]} for action in ids]

    def model_frame(self, frame):
        from PIL import ImageDraw

        result = frame.copy().convert("RGB")
        w, h = result.size
        draw = ImageDraw.Draw(result)
        draw.rectangle((int(w * .87), int(h * .965), w, h), fill=(25, 27, 33))
        if self.state(frame) == "menu":
            # The profile header is unrelated to these actions (UID, name, metadata).
            draw.rectangle((int(w * .048), 0, int(w * .4), int(h * .302)), fill=(25, 27, 33))
        result.thumbnail((896, 504))
        result.info.clear()
        return result

    def execute(self, action, frame, controls, executor, cancelled):
        if action not in {row["id"] for row in self.candidates(frame)}:
            raise ValueError("action is not admitted by the fresh UI profile")
        if cancelled.is_set():
            return InputReceipt(MoveStatus.CANCELLED, "none")
        if action in _MOTION or action == "wait":
            return run_action(action, controls, executor, cancel=cancelled)
        if action == "open_menu" or (action == "close_panel" and action not in self.buttons[self.state(frame)]):
            return executor.execute_input("esc", 60, cancel=cancelled)
        if action in _LOOK:
            executor.backend.look(_LOOK[action], 0)
            return InputReceipt(MoveStatus.SENT, "relative_mouse")
        button = self.buttons[self.state(frame)][action]
        w, h = frame.size
        executor.backend.click_client(button.x / (w - 1), button.y / (h - 1))
        return InputReceipt(MoveStatus.SENT, "left_click")
