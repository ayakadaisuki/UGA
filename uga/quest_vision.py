"""Simplified Chinese, client-relative OCR. This module never captures or acts."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC', s).lower() if c.isalnum())


def _distance_text(text):
    """Keep punctuation significant: `、25m` is not evidence of `25m`."""
    text = re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).lower()
    return text if re.fullmatch(r'(?:高处|低处|上方|下方)?[0-9]{1,5}m', text) else ''


def _distance_value(text):
    text = _distance_text(text)
    match = re.search(r'([0-9]+)m$', text)
    return int(match[1]) if match else None


def _overlapping(a, b):
    """Same OCR text lane, using real boxes rather than synthesized click targets."""
    l,t,r,d = a.box; x,y,z,bottom = b.box
    area = min((r-l)*(d-t), (z-x)*(bottom-y))
    return area > 0 and max(0, min(r,z)-max(l,x))*max(0, min(d,bottom)-max(t,y)) >= .5*area


def _distinct_labels(labels):
    """Deduplicate crop rereads; flag conflicting readings of the same text box."""
    result = []
    for label in sorted(labels, key=lambda l: (l.box[1], l.box[0])):
        duplicates = [old for old in result if _overlapping(old, label)]
        if any(norm(old.text) != norm(label.text) for old in duplicates):
            return None
        if not duplicates:
            result.append(label)
    return tuple(result)


def _within_one(a, b):
    """True when two normalized strings differ by at most one insertion/deletion/substitution."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) == 1
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


@dataclass(frozen=True)
class Label:
    text: str
    box: tuple[float, float, float, float]  # client-relative left, top, right, bottom

    @property
    def center(self):
        l,t,r,b = self.box
        return (l+r)/2, (t+b)/2

    def within(self, l, t, r, b):
        x,y = self.center
        return l <= x <= r and t <= y <= b


def labels_from_words(lines, size):
    """Split a WinRT 'line' spanning widely separated UI columns."""
    width, height = size
    result = []
    for line in lines:
        group = []
        def flush():
            if group:
                boxes = [w['b'] for w in group]
                result.append(Label(''.join(w['t'] for w in group), (
                    min(x for x,y,w,h in boxes)/width, min(y for x,y,w,h in boxes)/height,
                    max(x+w for x,y,w,h in boxes)/width, max(y+h for x,y,w,h in boxes)/height)))
        for word in line['words']:
            x, y, w, h = word['b']
            if group:
                px, py, pw, ph = group[-1]['b']
                if x-px-pw > max(2*h, width*.016) or x < px:
                    flush(); group = []
            group.append(word)
        flush()
    return result


def _run_ocr(path):
    try:
        res = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-File',
                              str(ROOT/'tools/quest-ocr.ps1'), str(path)], capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=12, check=False,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError('local Windows OCR unavailable or timed out') from exc
    if res.returncode:
        raise RuntimeError('Windows Chinese OCR unavailable; verify zh-CN OCR language pack')
    return json.loads(res.stdout.decode('utf-8-sig'))


def _ocr(frame):
    """Single-raster diagnostic. Returns labels relative to that raster."""
    from PIL import Image
    w = min(2304, 2*frame.width); h = round(w*frame.height/frame.width)
    with TemporaryDirectory(prefix='uga-quest-') as tmp:
        path = Path(tmp)/'view.png'
        frame.resize((w,h), Image.Resampling.LANCZOS).save(path)
        return labels_from_words(_run_ocr(path), (w,h))


def privacy_frame(frame):
    """Mask HUD UID and chat before serializing crops."""
    from PIL import ImageDraw
    img = frame.convert('RGB'); w,h = img.size; draw = ImageDraw.Draw(img)
    for box in [(0,.80,.29,1),(.84,.962,1,1)]:
        draw.rectangle(tuple(round(k*n) for k,n in zip(box,(w,h,w,h))), fill=(26,27,29))
    return img


# Normalized to the game client, not desktop/outer window dimensions. Tighter
# tracker crops retain the tiny unit letter which full-frame OCR often drops.
_ROIS = (
    ('tracker', (.0365, .222, .174, .290), 4),
    ('tracker_gold', (.035, .25, .17, .315), 4),
    ('quest_title', (.038, .224, .245, .259), 4),
    ('quest_title_white', (.039, .227, .174, .261), 5),
    ('quest', (.012, .13, .31, .43), 2),
    ('hud', (.378, .90, .627, .978), 3),
    ('options', (.512, .27, .956, .80), 2),
    ('speech', (.14, .705, .865, .96), 2),
    ('speaker', (.425,.743,.566,.836), 4),
    ('menubar', (.005, .004, .991, .136), 2),
    ('modal_title', (.39, .14, .61, .27), 3),
    ('cards_top', (.247, .405, .758, .48), 3),
    ('cards_bottom', (.247, .615, .758, .687), 3),
    ('modal_footer', (.642, .735, .766, .832), 4),
    ('menu_footer', (.67, .865, .99, .966), 2),
    ('controls', (.76, .83, .995, .96), 3),
)


def read_labels(frame):
    """Batch masked crops through one local WinRT process; undo crop + resize."""
    from PIL import Image
    frame = privacy_frame(frame)
    fw, fh = frame.size
    rois = _ROIS if fw/fh > 1.6 else (*_ROIS, ('overview', (0, 0, 1, 1), 2))
    with TemporaryDirectory(prefix='uga-quest-') as tmp:
        info = {}
        for name, rect, scale in rois:
            box = tuple(round(v*n) for v, n in zip(rect, (fw,fh,fw,fh)))
            crop = frame.crop(box)
            if min(crop.size) < 2:
                continue
            factor = min(scale*622/fh, 2304/max(crop.size))
            if name == 'quest_title_white':
                # Re-read the actual white tracker glyphs when sunlit scenery
                # bleeds through. Keep the normal crops as independent reads.
                rgb = crop.convert('RGB')
                crop = Image.new('L', rgb.size, 255)
                crop.putdata([0 if min(r,g,b) >= 195 and max(r,g,b)-min(r,g,b) <= 42 else 255
                              for r,g,b in rgb.get_flattened_data()])
            if name == 'tracker_gold':
                # Separate gold distance glyphs from textured ground and the white
                # title. Raw overlapping crops can read 118m as both 8m and 118m.
                rgb = crop.convert('RGB')
                crop = Image.new('L', rgb.size, 255)
                crop.putdata([0 if r>150 and g>110 and r-b>55 and g-b>25 and r>=g else 255
                              for r,g,b in rgb.get_flattened_data()])
                factor = min(max(2, scale*622/fh), 2304/max(crop.size))
            size = tuple(max(1, round(k*factor)) for k in crop.size)
            if name == 'tracker':
                crop = crop.resize(tuple(2*k for k in crop.size), Image.Resampling.BICUBIC)
            fn = name+'.png'
            method = Image.Resampling.NEAREST if name=='tracker_gold' else Image.Resampling.LANCZOS
            crop.resize(size, method).save(Path(tmp)/fn)
            info[fn] = (box, size)
        rows = _run_ocr(tmp)
    found = []; gold_distances = []
    for fn, (box, size) in info.items():
        left, top, right, bottom = box
        for entry in labels_from_words(rows.get(fn, []), size):
            l,t,r,b = entry.box
            entry = Label(entry.text, ((left+l*(right-left))/fw, (top+t*(bottom-top))/fh,
                                       (left+r*(right-left))/fw, (top+b*(bottom-top))/fh))
            if fn == 'tracker_gold.png':
                if _distance_text(entry.text):
                    gold_distances.append(entry)
                continue
            if not any(norm(old.text) == norm(entry.text) and
                       abs(old.center[0]-entry.center[0]) < .012 and
                       abs(old.center[1]-entry.center[1]) < .013 for old in found):
                found.append(entry)
    if len({_distance_text(l.text) for l in gold_distances}) == 1:
        gold = gold_distances[0]
        # An isolated crop may recover leading digits lost by the raw crop. It
        # cannot overrule a longer or conflicting raw reading, or another row.
        # In particular, deleting punctuation must never turn `、25m` into 25m
        # and replace the correctly read 125m at native 1920x1080 resolution.
        def supersedes(full, partial):
            longer, shorter = _distance_text(full.text), _distance_text(partial.text)
            return (longer and shorter and len(longer) > len(shorter) and
                    longer.endswith(shorter) and
                    full.within(.015,.25,.26,.33) and partial.within(.015,.25,.26,.33) and
                    abs(full.center[1]-partial.center[1]) < .025 and
                    full.box[0] <= partial.box[0]+.0015 and
                    abs(full.box[2]-partial.box[2]) < .004 and
                    full.box[2]-full.box[0] >= partial.box[2]-partial.box[0])
        if not any(supersedes(raw, gold) for raw in found):
            found = [raw for raw in found if not supersedes(gold, raw)]
            found.append(gold)
    return found


@dataclass(frozen=True)
class Scene:
    kind: str
    text: str = ''
    options: tuple[Label,...] = ()
    distance: int | None = None
    npc: str = ''
    album: tuple[str,...] = ()
    count: int | None = None
    vertical: str | None = None  # tracker-only: higher/lower, never inferred from distance


def _gold(frame, box):
    pixels = frame.crop(tuple(round(v*n) for v,n in zip(box, (*frame.size,*frame.size)))).convert('RGB')
    gold = sum(r > 175 and g > 125 and r-b > 65 and g-b > 25 and r >= g
               for r,g,b in pixels.get_flattened_data())
    return gold >= max(3, .04*pixels.width*pixels.height)


def _health_bar(frame):
    """Require a thin, bright green horizontal run in the player HP lane."""
    w,h = frame.size
    x0,x1 = round(.418*w),round(.565*w)
    y0,y1 = round(.912*h),round(.956*h)
    img = frame.convert('RGB'); px=img.load()
    def longest(y):
        best = run = 0
        for x in range(x0,x1):
            r,g,b=px[x,y]
            run = run+1 if g>155 and 40<g-r<115 and g-b>115 and 85<r<188 else 0
            best = max(run,best)
        return best
    thickness = 0
    for y in range(y0,y1):
        if longest(y) >= max(8,.027*w):
            thickness += 1
        elif 1 < thickness < .016*h:
            return True
        else:
            thickness = 0
    return 1 < thickness < .016*h


def _album(frame, labels, guide):
    # A client shot and a cropped modal have different title and footer lanes.
    modal_only = frame.width/frame.height < 1.6
    title,footer,cards = (((.34,.02,.66,.15),(.72,.81,.99,.98),(.035,.33,.92,.78)) if modal_only
                          else ((.39,.14,.61,.27),(.64,.73,.763,.837),(.245,.40,.752,.69)))
    if not any(l.within(*title) and norm(l.text)=='旅程记录' for l in labels):
        return None
    # Require the count *in* the collection caption, not the dimmed header.
    counts = set()
    for l in labels:
        if l.within(*footer):
            s = re.sub(r'\s+', '', unicodedata.normalize('NFKC', l.text))
            m = re.fullmatch(r'(?:搜集|收集)进度[:：]?([0-5])/5', s)
            if m: counts.add(int(m[1]))
    names = tuple(e['name'] for e in guide['endings'] if any(
        norm(l.text)==norm(e['name']) and l.within(*cards) for l in labels))
    if len(counts)==1 and len(names)==next(iter(counts)):
        return Scene('album', album=names, count=next(iter(counts)))
    return Scene('album')  # incomplete: empty is not evidence of a zero count


def _button_like_strip(frame):
    """Veto continue on long, horizontally aligned button edges in the choice lane.

    This is only negative evidence. Never synthesize a clickable label from a strip.
    """
    from PIL import Image
    grey = frame.convert('L').resize((240, 135), Image.Resampling.BILINEAR).load()
    edges = []
    for y in range(36, 107):
        signs = []
        for x in range(131, 221):
            delta = grey[x,y]-grey[x,y-2]
            signs.append(1 if delta >= 16 else -1 if delta <= -16 else 0)
        for sign in (-1, 1):
            if any(signs[x:x+28].count(sign) >= 24 for x in range(0, len(signs)-27, 3)):
                edges.append((y, sign))
    return any(3 <= y2-y1 <= 13 and s1 == -s2 for y1,s1 in edges for y2,s2 in edges)


_KAEYA_PORT_OPENING_LINE = '你为什么不在前线帮助我的儿子打仗，却在战争中途跑回了王宫？'


def kaeya_port_opening_dialogue(frame, labels):
    """Read-only evidence for the anonymous first line of this specific hangout."""
    controls = ''.join(norm(l.text) for l in labels if l.within(.015, .016, .29, .089))
    if '自动' not in controls or '跳过' not in controls or _health_bar(frame):
        return None
    # WinRT drops the three gold question marks in the recorded first scene.
    # Require their gold speaker lane AND the full observed line, not just UI.
    if not _gold(frame, (.470, .789, .525, .824)):
        return None
    for l in labels:
        if l.within(.29, .833, .80, .926) and norm(l.text) == norm(_KAEYA_PORT_OPENING_LINE):
            return Scene('kaeya_opening_cutscene', '？？？|'+l.text)
    return None


def inspect(frame, labels, guide):
    album = _album(frame, labels, guide)
    if album is not None:
        return album
    menu_words = ('邀约事件','旅程记录','查看旅途','停止追踪','任务总览','领取',
                  '祈愿','商店','购买','联机申请','角色详情','剧情概览','继续游玩')
    hud = any(l.within(.36,.90,.62,.985) and (re.search(r'lv\d',norm(l.text)) or
              re.search(r'\d+[/／]\d+', l.text)) for l in labels) or _health_bar(frame)
    speakers = [l for l in labels if l.within(.455,.72,.545,.86) and
                re.fullmatch(r'[\u3400-\u9fff]{1,9}', norm(l.text)) and _gold(frame,l.box)]
    dialogue_context = bool(speakers) and not hud and len({norm(l.text) for l in speakers}) == 1
    if any(any(s in norm(l.text) for s in menu_words) and not (
            dialogue_context and (l.within(.19,.80,.81,.94) or l.within(.55,.26,.95,.78)))
            for l in labels):
        return Scene('menu')
    if dialogue_context:
        speaker = speakers[0]
        def continue_label(label):
            return label.within(.35,.89,.65,.99) and norm(label.text) in ('点击继续','点击空白处继续')
        subs = _distinct_labels(l for l in labels if l.within(.19,.80,.81,.94) and
                                len(norm(l.text))>=3 and not continue_label(l) and
                                l.center[1]>speaker.center[1]+.015)
        if subs:
            text = norm(speaker.text)+'|'+''.join(norm(l.text) for l in subs)
            choices = _distinct_labels(l for l in labels if
                .53<=l.box[0]<=.87 and l.box[0]<l.box[2]<=.98 and
                .26<=l.box[1]<l.box[3]<=.80 and l.within(.55,.26,.95,.78) and
                re.search(r'[\u3400-\u9fff]{2}', norm(l.text)))
            if choices is None:
                return Scene('options_unreadable', text)
            if choices:
                return Scene('dialogue', text, choices)
            # OCR absence is never evidence of absent choices. A bottom diamond
            # is not enabled until verified against an actual client dialogue
            # frame; world markers or scene highlights are not continue prompts.
            if not _button_like_strip(frame) and any(continue_label(l) for l in labels):
                return Scene('dialogue', text)
            return Scene('options_unreadable', text)
    tracker_texts = {'与凯亚对话', '和凯亚对话', '与凯亚交谈', '与凯亚会合', '寻找凯亚',
                     '跟随凯亚', '找到凯亚', '前往晨曦酒庄', '前往奥摩斯港', '前往骑士团', '前往璃月港'}
    def canonical(text):
        t = norm(text)
        # Observed native 1080p frame: the narrow first glyph 与 was read as 一.
        # Retain the four exact quest/NPC glyphs rather than fuzzy substitutions.
        if t == '一凯亚对话':
            return '与凯亚对话'
        if t in tracker_texts:
            return t
        if len(t) >= 3:
            # Retain the known one-glyph dropout recovery, but do not turn an
            # arbitrary substituted task word into a navigation instruction.
            fuzzy = [e for e in tracker_texts if len(e) == len(t)+1 and _within_one(t, e)]
            if len(fuzzy) == 1:
                return fuzzy[0]
        return ''
    task = [l for l in labels if l.within(.015,.12,.31,.50) and canonical(l.text)]
    if hud and len({canonical(l.text) for l in task})==1:
        text = canonical(task[0].text)
        _,y=task[0].center
        range_texts = {_distance_text(l.text) for l in labels if l.within(.015,y+.001,.26,y+.064) and
                       abs(l.box[0]-task[0].box[0])<.032 and _distance_text(l.text)}
        ranges = {_distance_value(t) for t in range_texts}
        verticals = {rel for rel, names in (('higher',('高处','上方')), ('lower',('低处','下方')))
                     if any(t.startswith(names) for t in range_texts)}
        vertical = next(iter(verticals)) if len(verticals)==1 and len(ranges)==1 else None
        prompts = [l for l in labels if l.within(.51,.36,.83,.71)]
        names = set()
        for name in prompts:
            candidate = norm(name.text)
            if re.fullmatch(r'f[\u3400-\u9fff]{1,9}', candidate):
                names.add(candidate[1:])
            elif re.fullmatch(r'[\u3400-\u9fff]{1,9}', candidate) and any(
                    norm(k.text)=='f' and 0<name.center[0]-k.center[0]<.11 and
                    abs(name.center[1]-k.center[1])<.021 for k in prompts):
                names.add(candidate)
        npc = '凯亚' if names == {'凯亚'} else ''
        return Scene('world', text, distance=next(iter(ranges)) if len(ranges)==1 else None,
                     npc=npc, vertical=vertical)
    return Scene('unknown')
