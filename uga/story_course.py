"""A local, synthetic navigation -> story course for the harness.

This is **not** Genshin Impact and must never be reported as live evidence. It
exists so the same visual loop (read the frame, pick one action, verify the
change) can be exercised end to end on a machine with no game, no model, no
OCR and no desktop input:

* the world is drawn by PIL with a Chinese HUD, a minimap, a quest diamond,
  an F prompt, a dialogue box with a gold continue chevron, option rows and a
  completion badge;
* the controller receives **only the rendered frame** and returns one action;
  it never imports the environment, never reads player coordinates and never
  receives the dialogue text as data;
* the environment applies the action, checks collisions against its own mask
  and verifies the chosen option itself.

Every run writes `report.json`, `replay.gif` and keyframes. `real_game=False`
is written into the report on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json
import math
import random

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720                 # rendered client frame, same shape as a game shot
MAP = 2400                       # square world in map pixels
SCALE_M = 8.0                    # 8 map pixels per metre, only for the HUD text
MINIMAP = (12, 12, 176, 152)     # left/top/right/bottom, 164x140 like the real HUD
MM_SCALE = .075                  # minimap pixels per map pixel
CORRIDOR = 260                   # walkable path width
PLAYER_R = 16
PAD = 320                        # painted margin so the view never shows raw black

GOLD = (255, 196, 32)
CYAN = (54, 214, 244)
WATER = (26, 52, 86)
GRASS = (46, 58, 46)
PATH = (118, 104, 78)
FONT_FILES = (r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\msyh.ttc',
              r'C:\Windows\Fonts\simhei.ttf', r'C:\Windows\Fonts\Deng.ttf')


@lru_cache(maxsize=32)
def font(size):
    for path in FONT_FILES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap(a):
    return (a + 180.) % 360. - 180.


def _bearing(dx, dy):
    """Clockwise degrees from screen/map up, matching uga.quest_compass."""
    return math.degrees(math.atan2(dx, -dy)) % 360.


def _is_gold(r, g, b):
    return r > 225 and 150 < g < 225 and b < 80 and r - g > 45


def _walkable(r, g, b):
    """Path tan, including where the translucent camera fan has whitened it."""
    return r >= 95 and r - b >= 20 and 5 <= r - g <= 30 and g - b >= 8


@dataclass
class Layout:
    name: str
    route: list
    water: list
    npc: tuple
    start: tuple


def build_layout(seed: int = 7) -> Layout:
    """Deterministic hand-authored route with seeded jitter and pond placement."""
    rng = random.Random(seed)
    base = [(300, 2120), (620, 1900), (700, 1500), (1100, 1330),
            (1480, 1120), (1560, 760), (1240, 560), (1120, 420)]
    route = [base[0]] + [(x + rng.randint(-60, 60), y + rng.randint(-60, 60))
                         for x, y in base[1:-1]] + [base[-1]]
    # Each pond sits against one bank and only bites into the walkway, so the
    # obstacle is visible and must be skirted, but can never seal the corridor.
    ponds = []
    for i, radius in ((2, 56), (4, 52)):
        ax, ay = route[i - 1]
        bx, by = route[i + 1]
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy) or 1
        nx, ny = -dy / length, dx / length
        side = 1 if i == 2 else -1
        ponds.append((route[i][0] + nx * side * (CORRIDOR / 2 - 12) + rng.randint(-8, 8),
                      route[i][1] + ny * side * (CORRIDOR / 2 - 12) + rng.randint(-8, 8),
                      radius + rng.randint(0, 4)))
    name = ('港口西桥', '滩涂回廊', '旧码头栈道')[seed % 3]
    return Layout(name, route, ponds, route[-1], route[0])


def _path_mask(layout: Layout) -> Image.Image:
    mask = Image.new('L', (MAP, MAP), 0)
    draw = ImageDraw.Draw(mask)
    draw.line(layout.route, fill=255, width=CORRIDOR, joint='curve')
    # Butt caps would make the two endpoints narrower than the corridor.
    for x, y in (layout.route[0], layout.route[-1]):
        draw.ellipse((x - CORRIDOR / 2, y - CORRIDOR / 2,
                      x + CORRIDOR / 2, y + CORRIDOR / 2), fill=255)
    draw.ellipse((layout.npc[0] - 90, layout.npc[1] - 90,
                  layout.npc[0] + 90, layout.npc[1] + 90), fill=255)
    for x, y, r in layout.water:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    return mask


def _world_image(layout: Layout) -> Image.Image:
    """Painted map. The mask decides collisions; this only decides colours."""
    mask = _path_mask(layout)
    size = MAP + 2 * PAD
    art = Image.new('RGB', (size, size), (26, 30, 26))
    draw = ImageDraw.Draw(art)
    rng = random.Random(11)
    for _ in range(3600):  # deterministic ground speckle
        draw.point((rng.randrange(size), rng.randrange(size)), fill=(31, 36, 31))
    art.paste(PATH, (PAD, PAD), mask)
    for x, y, r in layout.water:
        x, y = x + PAD, y + PAD
        draw.ellipse((x - r - 4, y - r - 4, x + r + 4, y + r + 4), fill=(20, 42, 70))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=WATER)
        draw.ellipse((x - r + 10, y - r + 10, x + r - 10, y + r - 10), fill=(30, 60, 96))
    return art


@dataclass
class Course:
    """Environment state. Only `frame()` is exposed to the controller."""
    layout: Layout = field(default_factory=build_layout)
    seed: int = 7
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    phase: str = 'world'
    line: int = 0
    chosen: int | None = None
    steps: int = 0
    blocked_steps: int = 0
    transitions: list = field(default_factory=list)
    lines: tuple = ()
    options: tuple = ()
    _art: Image.Image | None = None
    _mask: Image.Image | None = None
    _mm_art: Image.Image | None = None

    def __post_init__(self):
        self.x, self.y = (float(v) for v in self.layout.start)
        self.yaw = 214.
        self.lines = ('这里的潮水比想象中急。', '你要找的旧航线图，我留在栈道尽头了。',
                      '不过在出发前，想听你说说打算怎么走。')
        # The correct option carries the gold seal; both texts are plausible,
        # so a wrong click is a real outcome and is reported as such.
        self.options = (('沿西岸绕开浅滩再向南', True), ('直接穿过浅滩抄近路', False))
        if self.seed % 2:
            self.options = self.options[::-1]
        self._mask = _path_mask(self.layout)
        self._art = _world_image(self.layout)
        self._mm_art = self._art.resize(((MAP + 2 * PAD) // 4, (MAP + 2 * PAD) // 4),
                                       Image.Resampling.BILINEAR)

    # ---------------- collision ----------------
    def _free(self, x, y) -> bool:
        # Eight compass samples, not four axis-aligned ones: a diagonal corridor
        # would otherwise look blocked while the view clearly shows a way on.
        ring = [(math.sin(math.radians(a)) * PLAYER_R, -math.cos(math.radians(a)) * PLAYER_R)
                for a in range(0, 360, 45)]
        for ox, oy in ((0, 0), *ring):
            px, py = int(x + ox), int(y + oy)
            if not (0 <= px < MAP and 0 <= py < MAP):
                return False
            if self._mask.getpixel((px, py)) < 128:
                return False
        return True

    def _move(self, amount: float) -> int:
        """6 px sub-steps; a blocked step slides +-25 deg like a wall graze."""
        sign = 1 if amount > 0 else -1
        moved = 0
        for _ in range(int(abs(amount) // 6)):
            for off in (0, 25, -25, 45, -45):
                rad = math.radians(self.yaw + off)
                dx, dy = math.sin(rad) * 6 * sign, -math.cos(rad) * 6 * sign
                if self._free(self.x + dx, self.y + dy):
                    self.x += dx
                    self.y += dy
                    moved += 6
                    break
            else:
                break
        return moved

    @property
    def distance_px(self):
        return math.hypot(self.layout.npc[0] - self.x, self.layout.npc[1] - self.y)

    def _to_screen(self, point):
        dx, dy = point[0] - self.x, point[1] - self.y
        rad = math.radians(self.yaw)
        return (dx * math.cos(rad) + dy * math.sin(rad),
                -dx * math.sin(rad) + dy * math.cos(rad))

    # ---------------- rendering ----------------
    def frame(self) -> Image.Image:
        side = 1480
        left, top = int(self.x + PAD - side / 2), int(self.y + PAD - side / 2)
        crop = self._art.crop((left, top, left + side, top + side))
        crop = crop.rotate(self.yaw, resample=Image.Resampling.BILINEAR)
        left, top = (side - W) // 2, (side - H) // 2
        view = crop.crop((left, top, left + W, top + H))
        draw = ImageDraw.Draw(view, 'RGBA')
        dist = self.distance_px
        if self.phase == 'world' and dist < 620:
            sx, sy = self._to_screen(self.layout.npc)
            self._diamond(draw, W / 2 + sx, H / 2 + sy - 26, 15)
        self._avatar(draw)
        self._hud(view, draw, dist)
        if self.phase == 'world' and dist < 96:
            self._prompt(draw)
        if self.phase == 'dialogue':
            self._dialogue(draw)
        if self.phase == 'options':
            self._options(draw)
        if self.phase in ('album', 'failed'):
            self._album(draw)
        return view

    def _diamond(self, draw, x, y, r):
        draw.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)],
                     fill=GOLD + (255,), outline=(120, 82, 12, 255), width=3)

    def _avatar(self, draw):
        """Simple third-person silhouette at the frame centre (rays start at r=80)."""
        x, y = W / 2, H / 2 + 34
        draw.ellipse((x - 30, y + 24, x + 30, y + 40), fill=(0, 0, 0, 70))
        draw.polygon([(x, y - 40), (x + 20, y + 26), (x, y + 12), (x - 20, y + 26)],
                     fill=(40, 46, 58, 255), outline=(18, 20, 24, 255))
        draw.ellipse((x - 9, y - 52, x + 9, y - 34), fill=(214, 198, 176, 255))
        draw.polygon([(x - 14, y - 44), (x + 14, y - 44), (x, y - 60)], fill=(52, 66, 92, 255))

    def _hud(self, view, draw, dist):
        draw.rectangle((12, 164, 293, 213), fill=(12, 13, 15, 180))
        draw.text((22, 172), '与凯亚对话', font=font(24), fill=(238, 236, 230))
        draw.text((186, 176), f'{round(dist / SCALE_M)} 米', font=font(19), fill=(178, 196, 206))
        left, top, right, bottom = MINIMAP
        sw, sh = right - left, bottom - top
        draw.rectangle((left - 3, top - 3, right + 3, bottom + 3), fill=(10, 11, 12, 210))
        # minimap window: sw/MM_SCALE map px, taken from the 1/4-scale art copy
        mw, mh = sw / (4 * MM_SCALE), sh / (4 * MM_SCALE)
        mx0 = (self.x + PAD) / 4 - mw / 2
        my0 = (self.y + PAD) / 4 - mh / 2
        tile = self._mm_art.crop((mx0, my0, mx0 + mw, my0 + mh))
        view.paste(tile.resize((sw, sh), Image.Resampling.BILINEAR), (left, top))
        # Camera fan drawn as two boundary lines only: a filled translucent
        # wedge would whiten the path underneath and change the walkable grid
        # whenever the camera turns.
        fan = Image.new('RGBA', (sw, sh), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fan)
        for half in (-42, 42):
            a = math.radians(self.yaw + half)
            fd.line([(sw / 2, sh / 2),
                     (sw / 2 + math.sin(a) * 36, sh / 2 - math.cos(a) * 36)],
                    fill=(255, 255, 255, 90), width=1)
        view.paste(fan, (left, top), fan)
        cx, cy = left + sw / 2, top + sh / 2
        dx, dy = self.layout.npc[0] - self.x, self.layout.npc[1] - self.y
        gx, gy = dx * MM_SCALE, dy * MM_SCALE
        gap = math.hypot(gx, gy)
        if gap > 62:  # clamp to the rim like a tracked marker
            gx, gy = gx * 62 / gap, gy * 62 / gap
        self._diamond(draw, cx + gx, cy + gy, 6)
        rad = math.radians(self.yaw)
        tip = (cx + math.sin(rad) * 9, cy - math.cos(rad) * 9)
        back = (cx - math.sin(rad) * 6, cy + math.cos(rad) * 6)
        side_a = (cx - math.cos(rad) * 5, cy - math.sin(rad) * 5)
        side_b = (cx + math.cos(rad) * 5, cy + math.sin(rad) * 5)
        draw.polygon([tip, side_a, back, side_b], fill=CYAN + (255,))
        draw.text((left + 4, bottom - 18), '本地关卡', font=font(13), fill=(226, 220, 206))

    def _prompt(self, draw):
        draw.rounded_rectangle((574, 404, 706, 456), 10, fill=(14, 15, 16, 190))
        draw.polygon([(592, 414), (614, 430), (592, 446)], fill=GOLD + (255,))
        draw.text((619, 412), 'F 交谈', font=font(25), fill=(246, 242, 232))

    def _dialogue(self, draw):
        draw.rectangle((150, 496, 1130, 664), fill=(10, 11, 14, 224))
        draw.rectangle((150, 496, 1130, 500), fill=(196, 168, 96, 255))
        draw.text((188, 512), '凯亚', font=font(22), fill=(226, 196, 118))
        draw.text((188, 556), self.lines[min(self.line, len(self.lines) - 1)],
                  font=font(27), fill=(240, 238, 232))
        if self.line >= len(self.lines) - 1:
            self._chevron(draw)
        else:
            draw.text((1082, 614), '空格', font=font(16), fill=(150, 152, 158))

    def _chevron(self, draw):
        x, y = 640, 628
        draw.polygon([(x - 13, y - 8), (x + 13, y - 8), (x, y + 9)], fill=GOLD + (255,))

    def _options(self, draw):
        draw.rectangle((140, 380, 1140, 690), fill=(8, 9, 11, 214))
        draw.text((176, 404), '选择回答', font=font(22), fill=(198, 202, 208))
        for i, (text, correct) in enumerate(self.options):
            y = 450 + i * 104
            draw.rounded_rectangle((176, y, 1104, y + 84), 12, fill=(20, 22, 24, 235),
                                   outline=(70, 72, 76, 255), width=2)
            if correct:
                draw.ellipse((198, y + 26, 230, y + 58), fill=GOLD + (255,),
                             outline=(248, 226, 150, 255), width=2)
                draw.ellipse((206, y + 34, 222, y + 50), fill=(255, 240, 190, 255))
            else:
                draw.ellipse((198, y + 26, 230, y + 58), fill=(96, 96, 100, 255))
            draw.text((246, y + 24), text, font=font(26), fill=(236, 234, 228))

    def _album(self, draw):
        ok = self.phase == 'album'
        draw.rectangle((330, 168, 950, 548), fill=(12, 14, 16, 238),
                       outline=(96, 92, 74, 255), width=2)
        cx = 640
        draw.ellipse((cx - 30, 202, cx + 30, 262), fill=(GOLD if ok else (174, 94, 82)) + (255,),
                     outline=(255, 240, 190, 255), width=3)
        draw.text((cx - 9, 216), '★', font=font(26), fill=(96, 62, 8))
        draw.text((cx - 92, 288), '邀约完成' if ok else '邀约中断', font=font(40),
                  fill=(240, 236, 224) if ok else (208, 150, 140))
        draw.text((cx - 150, 350), '结局 · 停留的时光' if ok else '选择了错误的回答',
                  font=font(24), fill=(212, 202, 176))
        draw.text((cx - 128, 400), '本地关卡演示 · 非实机记录', font=font(18), fill=(150, 154, 160))

    # ---------------- transitions ----------------
    def _note(self, kind, **extra):
        self.transitions.append(dict(step=self.steps, kind=kind, **extra))

    def act(self, action: dict) -> dict:
        self.steps += 1
        kind = (action or {}).get('kind', 'wait')
        moved = 0
        if kind == 'turn':
            delta = max(-25., min(25., float(action.get('value', 0))))
            self.yaw = (self.yaw + delta) % 360
        elif kind == 'walk' and self.phase == 'world':
            moved = self._move(max(-60., min(60., float(action.get('value', 34)))))
            if moved == 0:
                self.blocked_steps += 1
        elif kind == 'interact' and self.phase == 'world' and self.distance_px < 96:
            self.phase = 'dialogue'
            self.line = 0
            self._note('npc_to_dialogue')
        elif kind == 'advance' and self.phase == 'dialogue':
            if self.line >= len(self.lines) - 1:
                self.phase = 'options'
                self._note('dialogue_to_options')
            else:
                self.line += 1
                self._note('line', line=self.line)
        elif kind == 'choose' and self.phase == 'options':
            index = int(action.get('index', -1))
            if 0 <= index < len(self.options):
                self.chosen = index
                self.phase = 'album' if self.options[index][1] else 'failed'
                self._note('option', index=index, correct=self.options[index][1])
        return dict(moved=moved, phase=self.phase, blocked=moved == 0 and kind == 'walk')


# ------------------------------- vision ---------------------------------
# Only colour/shape reading. No OCR, no state access, no model.

def read_minimap(frame: Image.Image):
    """Return {'error_deg','heading_deg','target_deg','marker_gap'} or None."""
    left, top, right, bottom = MINIMAP
    roi = frame.convert('RGB').crop((left, top, right, bottom))
    px = roi.load()
    w, h = roi.size
    gold, cyan = [], []
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            if _is_gold(r, g, b):
                gold.append((x, y))
            elif b > 200 and g > 170 and r < 110:
                cyan.append((x, y))
    if len(gold) < 6 or len(cyan) < 10:
        return None
    ax = sum(p[0] for p in cyan) / len(cyan)
    ay = sum(p[1] for p in cyan) / len(cyan)
    tip = max(cyan, key=lambda p: (p[0] - ax) ** 2 + (p[1] - ay) ** 2)
    heading = _bearing(tip[0] - ax, tip[1] - ay)
    gx = sum(p[0] for p in gold) / len(gold)
    gy = sum(p[1] for p in gold) / len(gold)
    gap = math.hypot(gx - ax, gy - ay)
    if gap < 8:
        return None  # marker over the avatar: bearing indeterminate
    target = _bearing(gx - ax, gy - ay)
    return dict(error_deg=round(_wrap(target - heading), 2), heading_deg=round(heading, 2),
                target_deg=round(target, 2), marker_gap=round(gap, 1))


def _pixels(img):
    """Pillow 12 renamed getdata(); keep one seam for both."""
    return img.get_flattened_data() if hasattr(img, 'get_flattened_data') else img.getdata()


def _gold_ratio(frame, box):
    px = list(_pixels(frame.crop(box).convert('RGB')))
    if not px:
        return 0.
    return sum(1 for r, g, b in px if _is_gold(r, g, b)) / len(px)


def minimap_route(frame: Image.Image, cell: int = 3):
    """Clearance-weighted route on the north-up minimap; returns a bearing or None.

    The minimap is the only place where the whole local corridor is visible, so
    the coarse grid is planned there rather than by probing the 140-degree world
    fan. Cells are 3 screen pixels (~40 map px); the fan overlay is admitted by
    the same tan test, only lighter.
    """
    left, top, right, bottom = MINIMAP
    roi = frame.convert('RGB').crop((left + 4, top + 4, right - 4, bottom - 8))
    px = roi.load()
    w, h = roi.size
    cols, rows = w // cell, h // cell
    walk = [[False] * cols for _ in range(rows)]
    for gy in range(rows):
        for gx in range(cols):
            hits = 0
            for oy in (1, 2):
                for ox in (1, 2):
                    if _walkable(*px[gx * cell + ox, gy * cell + oy]):
                        hits += 1
            walk[gy][gx] = hits >= 3
    sx, sy = ((right-left)//2 - 4)//cell, ((bottom-top)//2 - 4)//cell
    # The avatar arrow and its outline are not path-coloured. Clear a small
    # block around the player, otherwise the grid flickers as the arrow turns
    # and the planned bearing flips between two symmetric routes.
    for gy in range(max(0, sy - 2), min(rows, sy + 3)):
        for gx in range(max(0, sx - 2), min(cols, sx + 3)):
            if math.hypot(gx - sx, gy - sy) <= 2.2:
                walk[gy][gx] = True
    gold = [(gx, gy) for gy in range(rows) for gx in range(cols)
            if _is_gold(*px[min(w - 1, gx * cell + 1), min(h - 1, gy * cell + 1)])]
    if gold:
        gx = sum(p[0] for p in gold) / len(gold)
        gy = sum(p[1] for p in gold) / len(gold)
    else:
        gx, gy = sx, sy - 8
    # A shortest path hugs inside corners. Penalize proximity to banks and
    # water, and forbid diagonal corner cutting on the visible path raster.
    from collections import deque
    from heapq import heappop, heappush
    neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    clear = [[0 if not v else 99 for v in row] for row in walk]
    edge = deque((x, y) for y in range(rows) for x in range(cols) if not walk[y][x])
    while edge:
        x, y = edge.popleft()
        for dx, dy in neighbors[:4]:
            xx, yy = x + dx, y + dy
            if 0 <= xx < cols and 0 <= yy < rows and clear[yy][xx] > clear[y][x] + 1:
                clear[yy][xx] = clear[y][x] + 1
                edge.append((xx, yy))
    seen = {(sx, sy): None}
    cost = {(sx, sy): 0.}
    queue = [(0., (sx, sy))]
    while queue:
        score, cur = heappop(queue)
        if score != cost[cur]:
            continue
        x, y = cur
        for dx, dy in neighbors:
            xx, yy = nxt = (x + dx, y + dy)
            if not (0 <= xx < cols and 0 <= yy < rows and walk[yy][xx]):
                continue
            if dx and dy and not (walk[y][xx] and walk[yy][x]):
                continue
            new = score + math.hypot(dx, dy) * (1 + 5 / clear[yy][xx]**2)
            if new < cost.get(nxt, math.inf):
                seen[nxt], cost[nxt] = cur, new
                heappush(queue, (new, nxt))
    if len(seen) < 6:
        return None
    want = (gx - sx, gy - sy)
    norm = math.hypot(*want) or 1
    # Prefer the reachable cell that is furthest along the marker direction.
    best = max(seen, key=lambda c: ((c[0] - sx) * want[0] + (c[1] - sy) * want[1]) / norm
               - .15 * math.hypot(c[0] - sx, c[1] - sy))
    if math.hypot(best[0] - sx, best[1] - sy) < 2:
        return None
    path = [best]
    while seen[path[-1]] is not None:
        path.append(seen[path[-1]])
    path.reverse()
    # A short look-ahead keeps the aim on the path instead of cutting the
    # corner straight across a pond four cells away.
    aim = path[min(len(path) - 1, 3)]
    bearing = _bearing((aim[0] - sx) * cell, (aim[1] - sy) * cell)
    return dict(aim_deg=round(bearing, 1), cells=len(seen), goal=list(best),
                direct=math.hypot(gx - sx, gy - sy) < 58)


def world_marker(frame: Image.Image):
    """Floating gold diamond above the NPC, in screen space, or None.

    Near the target the minimap marker sits on top of the avatar and the planned
    bearing becomes unstable; the world diamond is then the precise cue.
    """
    # Search only the near field: distant diamonds cannot establish a safe
    # shortcut across a bend. Channel masks avoid a full Python pixel loop.
    from PIL import ImageChops
    x0, y0 = W // 2 - 280, H // 2 - 306
    roi = frame.crop((x0, y0, x0 + 560, y0 + 560)).convert('RGB')
    r, g, b = roi.split()
    mask = ImageChops.multiply(r.point(lambda v: 255 if v > 225 else 0),
                               g.point(lambda v: 255 if 150 < v < 225 else 0))
    mask = ImageChops.multiply(mask, b.point(lambda v: 255 if v < 80 else 0))
    box = mask.getbbox()
    if not box or not (12 <= box[2]-box[0] <= 32 and 12 <= box[3]-box[1] <= 32):
        return None
    size = mask.histogram()[255]
    if size < 100:
        return None
    cx, cy = x0 + (box[0]+box[2]-1)/2, y0 + (box[1]+box[3]-1)/2
    dx, dy = cx - W / 2, cy + 26 - H / 2
    if math.hypot(dx, dy) < 30:
        return None
    return dict(angle=round(_bearing(dx, dy), 1), px=[round(cx), round(cy)],
                size=size)


def _bright_count(frame, box):
    return sum(1 for r, g, b in _pixels(frame.crop(box).convert('RGB'))
               if min(r, g, b) > 150 and max(r, g, b) < 236)


def sees_prompt(frame):
    return _gold_ratio(frame, (588, 410, 618, 450)) > .16


def sees_chevron(frame):
    """The chevron must sit inside a visually confirmed dialogue panel."""
    return dialogue_box(frame) and _gold_ratio(frame, (626, 620, 654, 638)) > .12


def dialogue_box(frame):
    """Read the dialogue panel's continuous gold rim and translucent dark lane."""
    rgb = frame.convert('RGB')
    rim = list(_pixels(rgb.crop((160, 496, 1120, 501))))
    # The muted panel rim is distinct from the saturated quest marker/seals.
    gold = sum(1 for r, g, b in rim
               if 180 <= r <= 210 and 150 <= g <= 185 and 80 <= b <= 115
               and 20 <= r - g <= 40 and 55 <= g - b <= 90)
    if gold / len(rim) <= .95:
        return False
    px = _pixels(rgb.crop((250, 505, 1060, 545)))
    # Alpha 224 over a bright world pixel can reach 43; over the tan road the
    # lane is (23, 22, 22), so an opaque-black threshold loses real dialogue.
    dark = sum(1 for r, g, b in px if max(r, g, b) < 46)
    return dark / (810 * 40) > .90


def sees_badge(frame):
    """Completion badge plus the album headline, not just any gold diamond."""
    return (_gold_ratio(frame, (606, 198, 674, 266)) > .30
            and _bright_count(frame, (300, 280, 980, 336)) > 220)


def options_panel(frame):
    """Option rows carry the '选择回答' header in near-white; nothing else does."""
    return _bright_count(frame, (176, 398, 340, 436)) > 30


def option_seals(frame):
    """Gold pixel count per row; empty list when the option panel is absent."""
    if not options_panel(frame):
        return []
    return [sum(1 for r, g, b in _pixels(frame.convert('RGB').crop((198, 476 + i * 104, 230, 508 + i * 104)))
                if _is_gold(r, g, b)) for i in range(2)]


def probe(frame: Image.Image, angles=(-70, -45, -25, 0, 25, 45, 70), reach=200):
    """Walkable-looking clearance per ray, measured upwards from the centre."""
    px = frame.convert('RGB').load()
    out = {}
    for ang in angles:
        rad = math.radians(ang)
        free = 0
        for r in range(30, reach, 10):
            x = int(W / 2 + math.sin(rad) * r)
            y = int(H / 2 - math.cos(rad) * r)
            if not (0 <= x < W and 0 <= y < H):
                break
            if _walkable(*px[x, y]):
                free += 1
            else:
                break
        out[ang] = free
    return out


@dataclass
class Controller:
    """Pixels in, one action out. Steering comes from the planned minimap route."""
    stall: int = 0
    waypoint_heading: float | None = None
    avoid_side: int = 1
    steps: int = 0
    detour: int = 0
    prev: Image.Image | None = None

    def _view_delta(self, frame):
        small = frame.convert('L').resize((64, 36), Image.Resampling.BILINEAR)
        if self.prev is None:
            self.prev = small
            return 99.
        from PIL import ImageChops
        diff = ImageChops.difference(small, self.prev)
        self.prev = small
        return sum(_pixels(diff)) / (small.width * small.height)

    def decide(self, frame: Image.Image) -> dict:
        self.steps += 1
        if sees_badge(frame):
            return dict(kind='stop', why='completion_badge')
        seals = option_seals(frame)
        if seals:
            winners = [i for i, count in enumerate(seals) if count >= 100]
            if len(winners) != 1:
                return dict(kind='wait', why='ambiguous_seal')
            return dict(kind='choose', index=winners[0], why='gold_seal')
        if sees_chevron(frame):
            return dict(kind='advance', why='continue_chevron')
        if dialogue_box(frame):
            # No chevron yet: an ordinary dialogue line always advances on the
            # advance key, and the box itself is the evidence that one is open.
            return dict(kind='advance', why='dialogue_line')
        if sees_prompt(frame):
            return dict(kind='interact', why='f_prompt_visible')
        mm = read_minimap(frame)
        diamond = world_marker(frame)
        if diamond and math.hypot(diamond['px'][0] - W/2, diamond['px'][1] + 26 - H/2) < 270:
            # The near marker overlaps the minimap arrow; the world diamond is
            # already camera-relative and does not require a minimap reading.
            aim, why = _wrap(diamond['angle']), 'aim_at_world_marker'
        elif mm is None:
            return dict(kind='turn', value=12, why='minimap_unreadable')
        else:
            if self.waypoint_heading is None:
                route = minimap_route(frame)
                if route:
                    self.waypoint_heading = route['aim_deg']
            # North-up route is unchanged by a camera-only turn. Commit to
            # one waypoint until the next translation: the fan occludes a
            # different strip of walkable pixels at each intermediate yaw.
            planned = self.waypoint_heading is not None
            aim = _wrap(self.waypoint_heading - mm['heading_deg']) if planned else mm['error_deg']
            why = 'follow_minimap_path' if planned else 'aim_at_marker'
        if self.detour > 0:
            # Hold the escape heading for a few steps. Re-aligning immediately
            # would walk straight back into the corner that caused the stall.
            self.waypoint_heading = None
            self.detour -= 1
            return dict(kind='walk', value=44, why='detour_walk')
        if abs(aim) > 15:
            return dict(kind='turn', value=max(-25., min(25., aim * .6)), why=why)
        # The plan already routes around water, so walk when aligned. Contact is
        # resolved by the environment's slide; if the minimap gap stops closing,
        # the detour is corrected here rather than by blocking every step.
        # A static view means the last walk did not move the character. The
        # minimap gap is clamped at the rim when the marker is far, so it cannot
        # serve as a progress signal on its own.
        if self._view_delta(frame) < 1.2:
            self.stall += 1
        else:
            self.stall = 0
        if self.stall >= 6:
            self.stall = 0
            clear = probe(frame)
            left = sum(clear[a] for a in (-70, -45, -25))
            right = sum(clear[a] for a in (25, 45, 70))
            self.avoid_side = 1 if right >= left else -1
            self.detour = 5
            return dict(kind='turn', value=25 * self.avoid_side, why='stall_recovery')
        self.waypoint_heading = None
        return dict(kind='walk', value=44, why='forward_clear')


# ------------------------------- runner ---------------------------------

def run_course(output_dir, seed: int = 7, *, max_steps: int = 260, on_step=None,
               cancelled=lambda: False, gif_every: int = 2, on_frame=None) -> dict:
    """Play the local course with the pixel-only controller; always writes files."""
    if not 1 <= max_steps <= 1000 or gif_every < 1:
        raise ValueError('max_steps must be 1..1000 and gif_every must be positive')
    out = Path(output_dir) / 'story_course'
    frames_dir = out / 'keyframes'
    frames_dir.mkdir(parents=True, exist_ok=True)
    env = Course(build_layout(seed), seed=seed)
    ctrl = Controller()
    start = monotonic()
    gif_frames, keyframes, actions, last_phase = [], [], {}, env.phase
    stop_reason, success, rows = 'step_budget', False, []

    for step in range(max_steps):
        if cancelled():
            stop_reason = 'cancelled'
            break
        frame = env.frame()
        decision = ctrl.decide(frame)
        if decision['kind'] == 'stop':
            stop_reason, success = decision.get('why', 'stopped'), env.phase == 'album'
            break
        result = env.act(decision)
        actions[decision['kind']] = actions.get(decision['kind'], 0) + 1
        row = dict(step=step + 1, phase=env.phase, decision=decision, result=result,
                   distance_px=round(env.distance_px, 1), yaw=round(env.yaw, 1))
        rows.append(row)
        if on_step:
            on_step(row)
        if env.phase != last_phase:
            path = frames_dir / f'phase-{env.phase}-{step + 1:03}.png'
            env.frame().save(path)
            keyframes.append(str(path.resolve()))
            last_phase = env.phase
        if step % gif_every == 0:
            preview = frame.resize((480, 270), Image.Resampling.BILINEAR)
            gif_frames.append(preview)
            if on_frame:
                on_frame(preview)
        if env.phase in ('album', 'failed'):
            stop_reason = 'album_visible' if env.phase == 'album' else 'wrong_option'
            success = env.phase == 'album' and sees_badge(env.frame())
            if env.phase == 'album' and not success:
                stop_reason = 'badge_unverified'
            break

    final = env.frame()
    final_path = out / 'final_frame.png'
    final.save(final_path)
    gif_path = out / 'replay.gif'
    preview = final.resize((480, 270), Image.Resampling.BILINEAR)
    if on_frame:
        on_frame(preview)
    gif_frames.append(preview)
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=140, loop=0)
    report = dict(mode='local_course', real_game=False, seed=seed, layout=env.layout.name,
                  success=success, stop_reason=stop_reason, step_count=env.steps,
                  blocked_steps=env.blocked_steps, chosen_option=env.chosen, transitions=env.transitions, actions=actions,
                  decision_authority='pixels_only_no_state_access',
                  final_phase=env.phase, elapsed_s=round(monotonic() - start, 2),
                  report_path=str((out / 'report.json').resolve()),
                  gif_path=str(gif_path.resolve()), final_frame=str(final_path.resolve()),
                  keyframes=keyframes, frames_dir=str(frames_dir.resolve()),
                  limits=['synthetic course, not Genshin Impact',
                          'no OCR: dialogue text is never read back',
                          'north-up minimap; camera and avatar share one heading here'])
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'trace.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows),
                                     encoding='utf-8')
    return report


def add_arguments(p):
    p.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--max-steps', type=int, default=260)
    p.add_argument('--play', action='store_true', help='open the manual Tk window (own window only)')


def play(seed: int = 7):
    """Manual try-out. Binds keys on its own Tk window; never sends OS input."""
    import tkinter as tk
    from PIL import ImageTk

    env = Course(build_layout(seed), seed=seed)
    root = tk.Tk()
    root.title(f'UGA 本地关卡 · {env.layout.name}（A 自动 / W、S 行走 / 左右转向 / F 交谈 / 空格和 1、2 对话 / Esc 退出）')
    canvas = tk.Canvas(root, width=W // 2, height=H // 2, highlightthickness=0, bg='#0b0c0e')
    canvas.pack()
    state = dict(auto=False, photo=None, ctrl=Controller())

    def draw():
        img = env.frame().resize((W // 2, H // 2), Image.Resampling.BILINEAR)
        state['photo'] = ImageTk.PhotoImage(img)
        canvas.delete('all')
        canvas.create_image(0, 0, anchor='nw', image=state['photo'])

    def tick():
        if state['auto'] and env.phase not in ('album', 'failed'):
            decision = state['ctrl'].decide(env.frame())
            if decision['kind'] == 'stop':
                state['auto'] = False
            else:
                env.act(decision)
        draw()
        root.after(120, tick)

    def key(event):
        k = event.keysym.lower()
        if k == 'w':
            env.act(dict(kind='walk', value=34))
        elif k == 's':
            env.act(dict(kind='walk', value=-34))
        elif k == 'left':
            env.act(dict(kind='turn', value=-20))
        elif k == 'right':
            env.act(dict(kind='turn', value=20))
        elif k == 'a':
            state['auto'] = not state['auto']
        elif k == 'f':
            env.act(dict(kind='interact'))
        elif k == 'space':
            env.act(dict(kind='advance'))
        elif k == '1':
            env.act(dict(kind='choose', index=0))
        elif k == '2':
            env.act(dict(kind='choose', index=1))
        elif k == 'escape':
            root.destroy()

    root.bind('<Key>', key)
    tick()
    root.mainloop()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog='python -m uga.story_course')
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.play:
        play(args.seed)
        return 0
    return course_command(args, parser)


def course_command(args, parser):
    from .session import new_run
    if not 1 <= args.max_steps <= 1000:
        parser.error('--max-steps must be 1..1000')
    report = run_course(new_run(args.output_dir, 'course'), args.seed, max_steps=args.max_steps)
    print(json.dumps({k: report[k] for k in ('success', 'stop_reason', 'step_count',
                                             'report_path', 'gif_path')}, ensure_ascii=False))
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
