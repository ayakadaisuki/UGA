"""Is the warming brazier really in the main view?

The acceptance run may only stop when the character is near the lamp *and* the
lamp is visible, so "warm pixels" is not enough: a golden pet, a lit tent, a snow
highlight and a warm rock all produce warm pixels. This module therefore asks two
independent witnesses. The normal acceptance branch requires both, while a
strong template match has an explicit high-threshold exception:

``parts``
    Local geometry around a bright warm blob: a dark roof band above it (or two or
    more lit roof vents), a dark plinth band below it, and a dark frame on at
    least one side. A glowing round orb floating in fog has none of these.

``template``
    Edge-magnitude normalised cross-correlation against stored crops of the same
    brazier, searched over a plausible size range only. Necks, ridges and HUD
    chrome do not survive the size floor.

The two are deliberately not combined into one score: a warm blob that passes one
witness and fails the other is reported as ``abstained`` (refuse to judge), not as
"lamp visible" and not as "no lamp". The report carries every measurement, the
rejected candidates and the reason string, so a human can audit a decision
without re-running anything.

Nothing here captures a screen, sends input or reads the game. It is a pure
function of one frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

SPEC_PATH = Path(__file__).resolve().parents[1] / 'data' / 'routes' / 'p28-lamp' / 'lamp.json'
VERSION = 'lamp-evidence/1'


class LampEvidenceError(ValueError):
    """The check was configured or fed something it cannot use."""


_default_spec: 'Spec | None' = None


# --------------------------------------------------------------------------- spec


@dataclass(frozen=True, slots=True)
class Spec:
    """Thresholds and template crops, all editable without touching this file."""

    hud_rects: tuple[tuple[float, float, float, float], ...]
    hud_circle: tuple[float, float, float] | None
    warm: dict
    shape: dict
    parts: dict
    template: dict
    templates: tuple[dict, ...]
    root: Path
    version: str = VERSION

    def rect_px(self, shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        height, width = shape
        out = []
        for x0, y0, x1, y1 in self.hud_rects:
            out.append((int(x0 * width), int(y0 * height),
                        int(x1 * width), int(y1 * height)))
        return out

    def as_dict(self) -> dict:
        return {'version': self.version, 'hud_rects': [list(r) for r in self.hud_rects],
                'hud_circle': list(self.hud_circle) if self.hud_circle else None,
                'warm': self.warm, 'shape': self.shape, 'parts': self.parts,
                'template': self.template,
                'templates': [t['name'] for t in self.templates]}


def load_spec(path: str | Path | None = None, *, reload: bool = False) -> Spec:
    """Read ``data/routes/p28-lamp/lamp.json``; cached because it never changes."""
    global _default_spec
    target = Path(path) if path is not None else SPEC_PATH
    if path is None and _default_spec is not None and not reload:
        return _default_spec
    try:
        raw = json.loads(target.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise LampEvidenceError(f'no lamp spec at {target}') from exc
    except json.JSONDecodeError as exc:
        raise LampEvidenceError(f'{target} is not valid JSON: {exc}') from exc
    templates = []
    for entry in raw.get('templates', []):
        crop = target.parent / entry['file']
        templates.append({**entry, 'path': crop})
    spec = Spec(hud_rects=tuple(tuple(float(v) for v in r) for r in raw['hud_rects']),
                hud_circle=tuple(float(v) for v in raw['hud_circle'])
                if raw.get('hud_circle') else None,
                warm=dict(raw['warm']), shape=dict(raw['shape']),
                parts=dict(raw['parts']), template=dict(raw['template']),
                templates=tuple(templates), root=target.parent,
                version=str(raw.get('version', VERSION)))
    if path is None:
        _default_spec = spec
    return spec


# ------------------------------------------------------------------------ helpers


def _cv():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the local extra
        raise LampEvidenceError(
            'lamp evidence needs OpenCV: pip install opencv-python-headless') from exc
    return cv2


def _np():
    import numpy as np
    return np


def to_bgr(frame, *, channel_order: str = 'bgr'):
    """Accept a PIL image, a BGR/RGB numpy array, or a path, and return BGR uint8."""
    np = _np()
    cv2 = _cv()
    if isinstance(frame, (str, Path)):
        data = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if data is None:
            raise LampEvidenceError(f'cannot read image: {frame}')
        return data
    if hasattr(frame, 'convert') and hasattr(frame, 'size'):
        frame = np.asarray(frame.convert('RGB'))
        channel_order = 'rgb'
    data = np.asarray(frame)
    if data.ndim == 2:
        return cv2.cvtColor(data.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if data.ndim != 3 or data.shape[2] not in (3, 4):
        raise LampEvidenceError(f'unsupported frame shape {data.shape}')
    if data.dtype != np.uint8:
        raise LampEvidenceError(f'expected uint8 pixels, got {data.dtype}')
    if data.shape[2] == 4:
        data = data[:, :, :3]
    if channel_order == 'rgb':
        return cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    return data


def _hsv(bgr):
    cv2 = _cv()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _longest_run(row) -> int:
    run = best = 0
    for value in row:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def play_area(shape: tuple[int, int], spec: Spec):
    """Pixels the detector may look at: the mini-map, HUD text and panels are out."""
    np = _np()
    height, width = shape
    keep = np.ones((height, width), bool)
    for x0, y0, x1, y1 in spec.rect_px(shape):
        keep[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    if spec.hud_circle:
        cx, cy, radius = spec.hud_circle
        yy, xx = np.mgrid[:height, :width]
        inside = (xx + 0.5 - cx * width) ** 2 + (yy + 0.5 - cy * height) ** 2 \
            <= (radius * width) ** 2
        keep &= ~inside
    return keep


def _in_hud(bbox, shape, spec: Spec) -> bool:
    """Candidate centre inside a HUD rect or the mini-map circle."""
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    height, width = shape
    for x0, y0, x1, y1 in spec.rect_px(shape):
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return True
    if spec.hud_circle:
        hx, hy, radius = spec.hud_circle
        if ((cx - hx * width) ** 2 + (cy - hy * height) ** 2) <= (radius * width) ** 2:
            return True
    return False


# ----------------------------------------------------------------------- witnesses


def warm_cores(bgr, spec: Spec) -> list[dict]:
    """Bright warm blobs, with the shape numbers that decide whether they are windows."""
    np = _np()
    cv2 = _cv()
    hsv = _hsv(bgr)
    hue = hsv[..., 0].astype(np.int16)
    sat = hsv[..., 1].astype(np.int16)
    val = hsv[..., 2].astype(np.int16)
    warm = spec.warm
    lit = ((hue >= warm['hue_min']) & (hue <= warm['hue_max'])
           & (sat >= warm['sat_min']) & (val >= warm['val_min']))
    # The middle of a lit window is nearly white, so a saturation floor alone
    # splits one window into several blobs. Hot near-white pixels join it back.
    hot = ((hue <= warm['hot_hue_max']) & (sat >= warm['hot_sat_min'])
           & (val >= warm['hot_val_min']))
    mask = (lit | hot).astype(np.uint8)
    keep = play_area(bgr.shape[:2], spec)
    mask &= keep.astype(np.uint8)
    kernel = int(spec.warm.get('close_px', 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    frame_area = float(bgr.shape[0] * bgr.shape[1])
    shape = spec.shape
    floor = max(shape['min_area_px'], shape['min_area_frac'] * frame_area)
    out = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < floor or w < shape['min_side_px'] or h < shape['min_side_px']:
            continue
        contours = cv2.findContours((labels == index).astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull)) or 1.0
        out.append({'bbox': [x, y, w, h], 'area': area,
                    'extent': round(area / float(w * h), 3),
                    'aspect': round(w / float(max(1, h)), 3),
                    'solidity': round(area / hull_area, 3),
                    # The bright end of the blob, not its median: a merged window
                    # bleeds into its own halo, and the halo would drag the
                    # reference brightness down until the stone frame stopped
                    # counting as "darker than the light".
                    'core_v': float(np.percentile(val[y:y + h, x:x + w], 90))})
    out.sort(key=lambda row: -row['area'])
    return out


def _band_dark(val, ratio: float, core_v: float, box, frame) -> float:
    height, width = val.shape
    y0, y1, x0, x1 = box
    iy0, iy1 = max(0, int(y0)), min(height, int(y1))
    ix0, ix1 = max(0, int(x0)), min(width, int(x1))
    if iy1 - iy0 < 2 or ix1 - ix0 < 2:
        return 0.0
    return float((val[iy0:iy1, ix0:ix1] <= ratio * core_v).mean())


def parts(bgr, core: dict, spec: Spec) -> dict:
    """Roof / plinth / side frame around one warm core, plus the lit vent slots."""
    np = _np()
    cv2 = _cv()
    hsv = _hsv(bgr)
    val = hsv[..., 2].astype(np.int16)
    hue = hsv[..., 0].astype(np.int16)
    sat = hsv[..., 1].astype(np.int16)
    x, y, w, h = core['bbox']
    core_v = core['core_v']
    ratio = spec.parts['dark_ratio']

    def widest(spans, *, left: float, right: float) -> float:
        """Max dark fraction over several vertical spans of the core box.

        The box is a merged blob, so its height already includes part of the roof
        or plinth; one fixed span would miss the part it is meant to measure.
        """
        best = 0.0
        for lo, hi in spans:
            band = (y + lo * h, y + hi * h, x - left * w, x + right * w)
            best = max(best, _band_dark(val, ratio, core_v, band, bgr))
        return best

    roof = widest(spec.parts['roof_spans'], left=0.15, right=1.15)
    plinth = widest(spec.parts['plinth_spans'], left=0.30, right=1.30)
    left_band = (y - 0.10 * h, y + 1.10 * h, x - 0.55 * w, x - 0.12 * w)
    right_band = (y - 0.10 * h, y + 1.10 * h, x + 1.12 * w, x + 1.55 * w)
    left = _band_dark(val, ratio, core_v, left_band, bgr)
    right = _band_dark(val, ratio, core_v, right_band, bgr)

    # Lit vents: a row of small warm slots in the roof band, as on the real brazier.
    ry0 = max(0, int(y - spec.parts['roof_spans'][-1][1] * h))
    ry1 = min(val.shape[0], int(y - 0.55 * h))
    rx0, rx1 = max(0, int(x - 0.15 * w)), min(val.shape[1], int(x + 1.15 * w))
    slots = 0
    if ry1 - ry0 > 4 and rx1 - rx0 > 4:
        patch_h = hue[ry0:ry1, rx0:rx1]
        patch_s = sat[ry0:ry1, rx0:rx1]
        patch_v = val[ry0:ry1, rx0:rx1]
        lit = ((patch_h >= spec.warm['hue_min']) & (patch_h <= spec.warm['hue_max'])
               & (patch_s >= spec.parts['vent_sat_min']) & (patch_v >= spec.parts['vent_val_min']))
        count, _, stats, _ = cv2.connectedComponentsWithStats(lit.astype(np.uint8), 8)
        for index in range(1, count):
            if stats[index][4] >= spec.parts['vent_min_px'] and stats[index][2] >= 2:
                slots += 1

    frame_ok = (min(left, right) >= spec.parts['side_min']
                and max(left, right) >= spec.parts['side_strict'])
    roof_ok = roof >= spec.parts['roof_min'] or slots >= spec.parts['vent_min_count']
    plinth_ok = plinth >= spec.parts['plinth_min']
    score = 0.0
    score += min(1.0, roof / max(1e-6, spec.parts['roof_min'])) * 0.3
    score += min(1.0, plinth / max(1e-6, spec.parts['plinth_min'])) * 0.3
    score += min(1.0, max(left, right) / max(1e-6, spec.parts['side_strict'])) * 0.2
    score += min(1.0, slots / max(1.0, float(spec.parts['vent_min_count']))) * 0.2
    return {'roof': round(roof, 3), 'plinth': round(plinth, 3), 'left': round(left, 3),
            'right': round(right, 3), 'slots': slots,
            'roof_ok': bool(roof_ok), 'plinth_ok': bool(plinth_ok), 'frame_ok': bool(frame_ok),
            'ok': bool(roof_ok and plinth_ok and frame_ok),
            'score': round(min(1.0, score), 3)}


def _edge_map(bgr):
    cv2 = _cv()
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    # One blur, on both sides: resampling the template by a few percent shifts every
    # edge, and an unblurred edge map decorrelates completely from a 5% size change.
    return cv2.GaussianBlur(mag, (5, 5), 1.5)


_TEMPLATE_CACHE: dict = {}


def _load_template(entry: dict, spec: Spec):
    """Edge map of one stored crop, cropped to the brazier box and cached per spec."""
    key = (str(spec.root), entry['name'], tuple(entry['box']), entry['source_width'])
    if key in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[key]
    cv2 = _cv()
    source = spec.root / entry['file']
    if entry.get('source'):
        source = spec.root.parents[2] / entry['source']
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        return None
    x0, y0, x1, y1 = entry['box']
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    edge = _edge_map(crop)
    if float(edge.std()) < spec.template['min_edge_std']:
        return None
    _TEMPLATE_CACHE[key] = (edge, entry)
    return _TEMPLATE_CACHE[key]


def template_witness(bgr, cores: Sequence[dict], spec: Spec) -> list[dict]:
    """Edge-NCC of every stored crop, over the size range a brazier can plausibly take.

    The crop was taken at ``source_width``, so a frame twice as wide shows the same
    object twice as big and the search scale follows that ratio. Scores from frames
    the brazier is not in stay under ``template.review`` even with the size floor.
    """
    np = _np()
    cv2 = _cv()
    work = _edge_map(bgr)
    height, width = work.shape
    hits = []
    for entry in spec.templates:
        loaded = _load_template(entry, spec)
        if loaded is None:
            continue
        edge, meta = loaded
        th, tw = edge.shape[:2]
        base = width / float(meta['source_width'])
        best = None
        for factor in spec.template['scales']:
            scale = base * float(factor)
            h, w = int(round(th * scale)), int(round(tw * scale))
            if h < spec.template['min_size_px'] or w < spec.template['min_size_px']:
                continue
            if h >= height or w >= width:
                continue
            patch = cv2.resize(edge, (w, h), interpolation=cv2.INTER_AREA)
            response = cv2.matchTemplate(work, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, where = cv2.minMaxLoc(response)
            if best is None or peak > best['score']:
                best = {'name': meta['name'], 'score': round(float(peak), 3),
                        'bbox': [int(where[0]), int(where[1]), w, h],
                        'scale': round(float(scale), 3), 'factor': float(factor)}
        if best is not None:
            hits.append(best)
    hits.sort(key=lambda row: -row['score'])
    return hits


# ------------------------------------------------------------------------ verdict


def _overlap(a, b, *, inset: float = 0.0) -> float:
    """Fraction of blob ``a`` inside box ``b`` (negative ``inset`` shrinks ``b``)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    bw, bh = bw * (1 - 2 * inset), bh * (1 - 2 * inset)
    bx, by = bx + b[2] * inset, by + b[3] * inset
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return ((x1 - x0) * (y1 - y0)) / float(aw * ah)


def inspect_lamp(frame, *, channel_order: str = 'bgr', spec: Spec | None = None,
                 use_template: bool = True) -> dict:
    """Decide whether the warming brazier is really visible in ``frame``.

    Returns a dict, always with ``visible`` (bool), ``reason`` (str) and ``bbox``
    (``[x, y, w, h]`` of the object, or ``None``). ``abstained`` means "cannot
    judge"; it is never a silent ``visible=False``: a caller that treats abstain
    as absence would be repeating the mistake this module exists to prevent.
    """
    spec = spec or load_spec()
    out = {'version': spec.version, 'visible': False, 'abstained': False,
           'reason': '', 'bbox': None, 'core_bbox': None, 'score': 0.0,
           'checks': {}, 'candidates': [], 'notes': []}
    try:
        bgr = to_bgr(frame, channel_order=channel_order)
    except LampEvidenceError as exc:
        out.update(abstained=True, reason=f'abstain: unreadable frame ({exc})')
        return out
    out['frame'] = [int(bgr.shape[1]), int(bgr.shape[0])]

    cores = warm_cores(bgr, spec)
    out['checks']['warm_cores'] = len(cores)
    if not cores:
        out['reason'] = 'no warm lit core outside the HUD'
        return out

    shape = spec.shape
    wanted = []
    rejected = []
    for core in cores:
        row = {'bbox': core['bbox'], 'area': core['area'], 'extent': core['extent'],
               'aspect': core['aspect'], 'solidity': core['solidity'],
               'core_v': round(core['core_v'], 1), 'rejected_by': []}
        x, y, w, h = core['bbox']
        if _in_hud((x, y, w, h), bgr.shape[:2], spec):
            row['rejected_by'].append('inside the HUD')
        if not (shape['extent_range'][0] <= core['extent'] <= shape['extent_range'][1]):
            row['rejected_by'].append(f"not a window shape: extent {core['extent']}")
        if not (shape['aspect_range'][0] <= core['aspect'] <= shape['aspect_range'][1]):
            row['rejected_by'].append(f"not a window shape: aspect {core['aspect']}")
        if core['solidity'] < shape['solidity_min']:
            row['rejected_by'].append(f"not a window shape: solidity {core['solidity']}")
        (wanted if not row['rejected_by'] else rejected).append((core, row))

    out['candidates'] = [row for _, row in wanted] + [row for _, row in rejected]
    if not wanted:
        out['reason'] = ('no blob looks like the brazier window '
                         f'({len(rejected)} warm blob(s) rejected)')
        return out

    hits = template_witness(bgr, [core for core, _ in wanted], spec) if use_template else []
    accept_at = spec.template['accept']
    strong_at = spec.template['strong']
    review_at = spec.template['review']

    accepted = None
    abstained = None
    for core, row in wanted:
        local = parts(bgr, core, spec)
        row['parts'] = local
        row['template'] = None
        row['template_score'] = 0.0
        # The crop that scored best has to land on this candidate, otherwise the
        # score belongs to a different part of the frame.
        if hits:
            inside = _overlap(core['bbox'], hits[0]['bbox'], inset=0.12)
            row['template_overlap'] = round(inside, 3)
            if inside >= spec.template['overlap_min']:
                row['template'] = hits[0]['name']
                row['template_score'] = hits[0]['score']
        score = max(row['template_score'], local['score'])
        row['score'] = round(score, 3)
        if row['template_score'] >= strong_at:
            # A near-identical crop at a plausible size is on its own enough; the
            # measured gap to the best non-lamp frame is wide (see the report).
            accepted = (core, row, 'template')
            break
        if local['ok'] and row['template_score'] >= accept_at:
            accepted = (core, row, 'parts+template')
            break
        if local['ok'] or row['template_score'] >= review_at:
            if abstained is None or score > abstained[1]['score']:
                abstained = (core, row, None)
    if use_template and not hits:
        out['notes'].append('no template could be loaded, only the parts witness ran')

    decided = accepted or abstained
    if decided is None:
        out['candidates'] = _merge(out['candidates'], wanted[0][1])
        out['reason'] = ('warm blob present but neither the roof/plinth layout nor the '
                         'brazier template confirmed it')
        return out

    core, row, basis = decided
    kind = 'accept' if accepted else 'abstain'
    out['candidates'] = _merge(out['candidates'], row)
    x, y, w, h = core['bbox']
    object_box = [max(0, int(x - 0.6 * w)), max(0, int(y - 1.4 * h)),
                  int(2.2 * w), int(3.0 * h)]
    object_box[2] = min(object_box[2], bgr.shape[1] - object_box[0])
    object_box[3] = min(object_box[3], bgr.shape[0] - object_box[1])
    out['core_bbox'] = list(core['bbox'])
    out['score'] = row.get('template_score', 0.0)
    out['object_score'] = row.get('score', 0.0)
    if kind == 'accept':
        out.update(visible=True, basis=basis, bbox=object_box,
                   reason=(f"brazier window at {core['bbox']} with "
                           f"roof={row['parts']['roof']} plinth={row['parts']['plinth']} "
                           f"sides={row['parts']['left']}/{row['parts']['right']} "
                           f"vents={row['parts']['slots']} and template "
                           f"{row['template']}={row['template_score']} ({basis})"))
        return out
    out.update(abstained=True, bbox=None,
               reason=('abstain: one witness only (parts '
                       f"{'pass' if row['parts']['ok'] else 'fail'}, template "
                       f"{row['template_score']}); not enough to call it the brazier"))
    return out


def _merge(rows: list[dict], extra: dict) -> list[dict]:
    """Keep the per-candidate report in one place, updated with the latest numbers."""
    for row in rows:
        if row['bbox'] == extra['bbox']:
            row.update({k: v for k, v in extra.items() if k != 'rejected_by'})
            return rows
    rows.append(extra)
    return rows


def describe(frame, **kwargs) -> str:
    """One-line human summary of an inspection, for logs and traces."""
    out = inspect_lamp(frame, **kwargs)
    where = out['bbox'] or out['core_bbox']
    return (f"visible={out['visible']} abstained={out['abstained']} "
            f"bbox={where} score={out['score']} :: {out['reason']}")


# ---------------------------------------------------------------------------- cli


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m uga.lamp_evidence <frame> [<frame> ...]`` -- read frames, judge, print."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print('usage: python -m uga.lamp_evidence FRAME [FRAME ...]', file=sys.stderr)
        return 2
    spec = load_spec()
    for path in args:
        result = inspect_lamp(path, spec=spec)
        print(f'== {path}')
        print(f'   {describe(path)}')
        print('   spec', json.dumps(spec.as_dict())[:400])
    return 0


if __name__ == '__main__':  # pragma: no cover - manual entry point
    raise SystemExit(main())