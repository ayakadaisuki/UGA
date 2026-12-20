"""Compile intact local guide footage and legacy step metadata into a draft Guide Pack v2.

Input is read-only. --candidate NODE:PRIMITIVE is a data selection, not a
capability grant. Optional timed transcripts are JSONL {start_ms,end_ms,text}
(or SRT/VTT cues) on the source video's timeline. Operator reference slots are
ordered timestamps; observations are candidate labels, not review decisions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

import av
import cv2
import numpy as np
from PIL import Image

from .guide_pack_v2 import sha256_file, validate_guide_pack
from .map_vision import windows_native_ocr
from .observation import read_f_prompt_text
from .p28_heading import measure_avatar

UNKNOWN = 'unknown'
PRIMITIVES = ('navigate', 'interact', 'device_aim')


def span(start, end):
    return {'start_ms': start, 'end_ms': end}


def layout_regions(rgb):
    """Return conservative full-frame ROI proposals, never a modified image."""
    h, w = rgb.shape[:2]

    def region(kind, box, status, role):
        return {'type': kind, 'box_px': box, 'status': status, 'role': role}

    # Author-style large circular map: require a large cyan player glyph
    # near the zoom panel center and an enclosing circular boundary.
    tile = cv2.resize(rgb[:int(h * .57), :int(w * .34)], (160, 152), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (84, 125, 140), (103, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    glyph = any(35 <= int(s[4]) <= 650 and 49 < x < 92 and 47 < y < 93
                for s, (x, y) in zip(stats[1:], centers[1:]))
    zoom = UNKNOWN
    if glyph:
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (5, 5), 0), cv2.HOUGH_GRADIENT,
                                   1.2, 34, param1=85, param2=26, minRadius=56, maxRadius=79)
        if circles is not None and any(57 < x < 86 and 54 < y < 87 for x, y, _ in circles[0]):
            zoom = [0, 0, round(.305 * w), round(.53 * h)]
    # Without map-overlay calibration, only label native geometry where the
    # P28 arrow independently matches that geometry. Never feed detected zoom.
    avatar = measure_avatar(rgb) if zoom == UNKNOWN else {}
    native = UNKNOWN
    if (avatar.get('deg') is not None and avatar['confidence'] >= .55
            and w > 900 and not glyph):
        native = [round(.031 * w), round(.017 * h), round(.143 * w), round(.216 * h)]
    return [region('main_view', [round(.31*w), round(.12*h), round(.82*w), round(.76*h)],
                   'candidate', 'central optical comparison ROI; full frame retained'),
            region('native_minimap', native, 'detected' if native != UNKNOWN else UNKNOWN,
                   'native HUD geometry only; never substitute an author overlay'),
            region('zoomed_minimap', zoom, 'detected' if zoom != UNKNOWN else UNKNOWN,
                   'author overlay; not native minimap coordinates'),
            region('subtitle', [round(.28*w), round(.73*h), round(.74*w), round(.855*h)],
                   'candidate', 'subtitle OCR search area'),
            region('chapter_bar', [round(.038*w), round(.815*h), round(.945*w), h],
                   'candidate', 'bottom strip and protruding labels; organization only, not completion')]


def shot_features(rgb):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb[int(.12*h):int(.77*h), int(.31*w):int(.82*w)], (96, 64),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)
    return gray, hist, float(gray.mean()), float((gray < .095).mean())


def detect_edits(samples):
    """Detect candidate intervals from (PTS ms, features, expected interval ms).

    A speed candidate is a sustained relative motion surge. No single edited
    video can identify playback speed versus rapid camera/game movement.
    """
    dark_run = [samples[0]] if samples and samples[0][1][3] > .92 else []
    history, surge = [], []
    for left, right in zip(samples, samples[1:]):
        t0, fa, i0 = left
        t1, fb, i1 = right
        a, ha, la, da = fa
        b, hb, lb, db = fb
        gap = t1 - t0
        nominal = max(i0, i1)
        diff = float(np.abs(a - b).mean())
        structure = float(np.mean(np.abs(cv2.Sobel(a, -1, 1, 0) - cv2.Sobel(b, -1, 1, 0))))
        hist = cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)
        kind, score = None, 0.0
        if gap > max(nominal * 1.65, nominal + 50):
            kind, score = 'sampling_gap', 1.0
        elif db > .92 >= da and la - lb > .045:
            kind, score = 'fade_out_candidate', .72
        elif da > .92 >= db and lb - la > .045:
            kind, score = 'fade_in_candidate', .72
        elif da >= .92 and db >= .92:
            if not dark_run:
                dark_run = [left]
            dark_run.append(right)
        elif gap <= nominal * 1.65 and diff > .145 and hist > .48:
            kind, score = 'hard_cut_candidate', min(.99, .45 + .35 * hist + diff / 2)
        if kind:
            yield t0, t1, kind, round(score, 3)
            history.clear()
            surge.clear()
        elif nominal >= 100 and diff > max(.072, 2.1 * statistics.median(history or [.05])) and da < .85 and db < .85:
            surge.append((t0, t1))
            if len(surge) == 4:
                yield surge[0][0], t1, 'speed_candidate', .43
                surge.clear()
        else:
            surge.clear()
            if nominal >= 100:
                history = (history + [diff])[-18:]
        if db < .92:
            dark_run.clear()


def _region_box(regions, kind):
    return next(r['box_px'] for r in regions if r['type'] == kind)


def smooth_avatar(samples):
    """Confidence-weighted circular mean of a contiguous startup run."""
    initial = samples[:5]
    if len(initial) < 3 or any(b['frame']['time_ms'] - a['frame']['time_ms'] > 300
                               for a, b in zip(initial, initial[1:])):
        return UNKNOWN
    total = sum(s['confidence'] for s in initial)
    if not total:
        return UNKNOWN
    x = sum(s['confidence'] * math.cos(math.radians(s['deg'])) for s in initial)
    y = sum(s['confidence'] * math.sin(math.radians(s['deg'])) for s in initial)
    agreement = math.hypot(x, y) / total
    if agreement < .88:
        return UNKNOWN
    return {**initial[0], 'deg': round(math.degrees(math.atan2(y, x)) % 360, 2) % 360,
            'confidence': round(agreement * total / len(initial), 3)}


def _blocked(cuts, lo, hi):
    return any(c['type'] != 'speed_candidate' and c['time']['end_ms'] > lo
               and c['time']['start_ms'] < hi for c in cuts)


def navigation(samples, start, cuts):
    headings, points = [], []
    previous = origin = None
    for ref, image in samples:
        rgb = np.asarray(image)
        layout = layout_regions(rgb)
        box = _region_box(layout, 'native_minimap')
        if box == UNKNOWN:
            previous = None
            continue
        h = measure_avatar(rgb)
        if h.get('deg') is None or h['confidence'] < .55:
            previous = None
            continue
        headings.append({'deg': h['deg'], 'confidence': h['confidence'], 'frame': ref,
                         'role': 'avatar_arrow_image_space_not_camera'})
        if origin is not None and previous is None:
            continue  # never bridge a missing/zoomed frame in a continuous track
        x0, y0, x1, y1 = box
        patch = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        yc, xc = np.ogrid[:patch.shape[0], :patch.shape[1]]
        radius = min(patch.shape) / 2
        r2 = (yc - patch.shape[0] / 2)**2 + (xc - patch.shape[1] / 2)**2
        ring = ((r2 < (.87*radius)**2) & (r2 > (.28*radius)**2)).astype(np.float32)
        patch = (patch - patch.mean()) * ring
        if previous is not None:
            old, old_ref = previous
            if ref['time_ms'] - old_ref['time_ms'] > 300 or _blocked(cuts, old_ref['time_ms'], ref['time_ms']):
                previous = None
                continue
            (dx, dy), response = cv2.phaseCorrelate(old, patch)
            if not all(map(math.isfinite, (dx, dy, response))) or response < .38 or math.hypot(dx, dy) > .20*radius:
                previous = None
                continue
            if not points:
                points.append({'dx_px': 0, 'dy_px': 0, 'confidence': min(1., response), 'frame': old_ref})
            points.append({'dx_px': round(points[-1]['dx_px'] - dx, 2),
                           'dy_px': round(points[-1]['dy_px'] - dy, 2),
                           'confidence': round(min(1., response), 3), 'frame': ref})
        previous = patch, ref
        origin = ref if origin is None else origin
    initial = UNKNOWN
    if headings and headings[0]['frame']['time_ms'] - start <= 350:
        run = []
        for h in headings:
            if run and _blocked(cuts, run[-1]['frame']['time_ms'], h['frame']['time_ms']):
                break
            run.append(h)
        initial = smooth_avatar(run)
    return {'heading_samples': headings, 'startup_avatar_heading': initial, 'safe_start_heading': UNKNOWN,
            'trajectory': {'role': 'unverified_relative_minimap_pixels_not_world', 'points': points}
            if len(points) >= 2 else UNKNOWN}


def reference_candidates(refs, cuts, focus, chosen=(), observations=(), *, fps=30.0):
    result = dict(before=UNKNOWN, target=UNKNOWN, after=UNKNOWN, continuity=UNKNOWN, basis=UNKNOWN,
                  before_observation=UNKNOWN, target_observation=UNKNOWN, after_observation=UNKNOWN)
    unique = {r['time_ms']: r for r in refs}
    ordered = [unique[t] for t in sorted(unique)]
    if chosen:
        # Match within source-frame granularity, not a fixed 35ms: footage may
        # be variable-frame-rate and 30fps PTS rounding can exceed 35ms.
        ordered = [min(ordered, key=lambda r: abs(r['time_ms'] - t)) for t in chosen] if ordered else []
        frame_ms = math.ceil(1000 / max(1.0, fps))
        sample_ms = focus.get('sampling_ms', 0) if focus != UNKNOWN else 0
        tolerance = max(35, frame_ms + sample_ms)
        if len(ordered) != 3 or len({r['time_ms'] for r in ordered}) != 3 or any(
                abs(r['time_ms'] - t) > tolerance for r, t in zip(ordered, chosen)):
            raise ValueError('operator reference times could not be matched to distinct decoded frames')
    else:
        # Prefer a brief unbroken candidate window, rather than treating widely
        # spaced legacy frames at the ends of a chapter as a continuous clip.
        choices = [ordered[i:i+3] for i in range(len(ordered)-2)]
        ordered = next((s for s in choices if s[-1]['time_ms'] - s[0]['time_ms'] <= 3500
                        and not _blocked(cuts, s[0]['time_ms'], s[-1]['time_ms'])), [])
    if len(ordered) < 3:
        return result
    lo, hi = ordered[0]['time_ms'], ordered[-1]['time_ms']
    if lo == hi or len({r['time_ms'] for r in ordered}) != 3:
        raise ValueError('reference slots require distinct timestamps')
    blocked = _blocked(cuts, lo, hi)
    if blocked and not chosen:
        return result
    dense = focus != UNKNOWN and focus['time']['start_ms'] <= lo <= hi <= focus['time']['end_ms']
    result.update(zip(('before', 'target', 'after'), ordered))
    result.update(continuity='possible_cut_or_gap' if blocked else 'no_cut_detected' if dense else UNKNOWN,
                  basis='operator_supplied_candidate' if chosen else 'temporal_candidate')
    if observations:
        result.update(zip(('before_observation', 'target_observation', 'after_observation'), observations))
    return result


class FrameStore:
    def __init__(self, directory, pack_parent):
        self.directory = directory.resolve()
        self.pack_parent = pack_parent.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.seen = {}

    def _record(self, path, time_ms, source):
        try:
            relative = Path(os.path.relpath(path, self.pack_parent)).as_posix()
        except ValueError:  # Windows: different drive
            relative = path.as_posix()
        return {'path': relative, 'time_ms': time_ms, 'sha256': sha256_file(path), 'source': source}

    def video(self, ms, frame):
        if ms not in self.seen:
            path = self.directory / f'pts_{ms:09d}.jpg'
            # Do not write through a symlink to something outside the output directory.
            if path.is_symlink():
                raise ValueError(f'symlink output: {path}')
            frame.to_image().save(path, quality=89, subsampling=0)
            self.seen[ms] = self._record(path, ms, 'video_pts')
        return self.seen[ms]

    def legacy(self, root, row):
        src = (root / row['path']).resolve()
        if not src.is_relative_to(root) or src.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError(f'invalid legacy frame path: {src}')
        ms = round(row['time_seconds'] * 1000)
        digest = sha256_file(src)
        if row.get('sha256') != digest:
            raise ValueError(f'legacy frame digest mismatch: {src}')
        path = self.directory / f'legacy_{ms:09d}_{digest[:16]}{src.suffix.lower()}'
        if path.is_symlink():
            raise ValueError(f'symlink output: {path}')
        if not path.exists():
            path.write_bytes(src.read_bytes())
        return self._record(path, ms, 'legacy_frame_manifest')

    def image(self, ref):
        with Image.open(self.pack_parent / ref['path']) as image:
            return image.convert('RGB')


def scan_video(path, store, interval_ms, focus_span, focus_step, startup_spans):
    """Decode once. Dense windows check edit candidates at native PTS cadence."""
    signatures, focus_frames, startup, decoded = [], [], {}, {}
    with av.open(str(path), mode='r') as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        fps = float(stream.average_rate or stream.base_rate)
        native_ms = max(1, round(1000 / fps))
        w, h = stream.width, stream.height
        base_pts = stream.start_time
        last = next_sample = next_focus = 0
        active_startups = sorted(startup_spans.items(), key=lambda item: item[1][0])
        next_starts = {key: lo for key, (lo, _) in active_startups}
        # Keep only a bounded rolling set of decoder frames. Detect on the full
        # signature series later, then seek just the bracketing event PTSs.
        for picture in container.decode(stream):
            if picture.pts is None:
                continue
            if base_pts is None:
                base_pts = picture.pts
            ms = round(float((picture.pts - base_pts) * stream.time_base) * 1000)
            if ms < 0:
                continue
            last = ms
            in_focus = focus_span is not None and focus_span[0] <= ms <= focus_span[1]
            if ms >= next_sample or in_focus:
                thumb = picture.to_ndarray(format='rgb24', width=256, height=144)
                signatures.append((ms, shot_features(thumb), native_ms if in_focus else interval_ms))
                if ms >= next_sample:
                    next_sample = (ms // interval_ms + 1) * interval_ms
            if in_focus and ms >= next_focus:
                focus_frames.append(store.video(ms, picture))
                next_focus = focus_span[0] + ((ms - focus_span[0]) // focus_step + 1) * focus_step
            for key, (lo, hi) in active_startups:
                if lo <= ms <= hi and ms >= next_starts[key]:
                    startup.setdefault(key, []).append(store.video(ms, picture))
                    next_starts[key] = lo + ((ms-lo)//200 + 1)*200
        duration = max(last + native_ms, round(float(stream.duration * stream.time_base) * 1000)
                       if stream.duration is not None else 0)
        events = sorted(detect_edits(signatures))
        needed = sorted({ms for begin, end, _, _ in events for ms in (begin, end)} - store.seen.keys())
        # Re-decode sequentially; coarse scans can yield many nearby events and
        # random seeks per event repeatedly decode the same GOP.
        if needed:
            container.seek(base_pts, stream=stream)
            idx = 0
            for picture in container.decode(stream):
                if picture.pts is None:
                    continue
                ms = round(float((picture.pts - base_pts) * stream.time_base) * 1000)
                if ms == needed[idx]:
                    store.video(ms, picture)
                    idx += 1
                    if idx == len(needed):
                        break
            if idx != len(needed):
                raise ValueError(f'could not re-decode evidence PTS {needed[idx]}ms')
        cuts = [{'time': span(lo, hi), 'type': kind, 'confidence': score,
                 'frames': [store.seen[lo], store.seen[hi]], 'speed_multiplier': UNKNOWN}
                for lo, hi, kind, score in events]
    focus = UNKNOWN
    if focus_span:
        lo, hi = focus_span
        if not 0 <= lo < hi <= duration or len(focus_frames) < 2:
            raise ValueError('focus range is outside decodable footage or has too few frames')
        focus = {'time': span(lo, hi), 'sampling_ms': focus_step, 'frames': focus_frames,
                 'continuity': 'possible_cut_or_gap' if _blocked(cuts, lo, hi) else 'no_cut_detected'}
    return {'width': w, 'height': h, 'fps': fps, 'time': span(0, duration)}, cuts, focus, startup


_TIMECODE = re.compile(r'(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})')


def read_transcript(path):
    if path is None:
        return []
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() not in ('.srt', '.vtt'):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = []
        for block in re.split(r'\n\s*\n', text.strip()):
            lines = block.splitlines()
            for i, line in enumerate(lines):
                times = list(_TIMECODE.finditer(line))
                if '-->' not in line or len(times) != 2:
                    continue
                def ms(match):
                    h, m, s, milli = (int(v or 0) for v in match.groups())
                    return ((h*60 + m)*60 + s)*1000 + milli
                rows.append({**span(*map(ms, times)), 'text': '\n'.join(lines[i+1:])})
                break
        if text.strip() and not rows:
            raise ValueError('no valid timed subtitle cues')
    for row in rows:
        if (type(row['start_ms']) is not int or type(row['end_ms']) is not int
                or not 0 <= row['start_ms'] <= row['end_ms'] or not row['text'].strip()):
            raise ValueError('invalid external transcript interval or text')
    return sorted(rows, key=lambda row: row['start_ms'])


def annotation(text, source, at, frame=UNKNOWN):
    return {'text': text, 'source': source, 'confidence': UNKNOWN, 'time': at, 'frame': frame}


def _ocr(image, box, enabled):
    if not enabled or box == UNKNOWN:
        return UNKNOWN
    items = windows_native_ocr(image.crop(tuple(box)), timeout_s=3.0)
    return ' | '.join(str(item['text']).strip() for item in items if item.get('text')) or UNKNOWN


def _point_annotation(text, source, ref):
    return UNKNOWN if text == UNKNOWN else annotation(text, source, span(ref['time_ms'], ref['time_ms']), ref)


def _step_bounds(row):
    times = row['video_time_range']
    return tuple(round(times[f'{side}_seconds'] * 1000) for side in ('start', 'end'))


def _execution(primitive, title):
    if not primitive:
        return UNKNOWN
    return dict(primitive=primitive, preconditions=UNKNOWN, recovery_anchor=UNKNOWN,
                recovery_level=UNKNOWN, enter_mode=UNKNOWN, exit_mode=UNKNOWN, target=title,
                max_step_ms=UNKNOWN, timeout_ms=UNKNOWN, on_failure='stop_and_relocalize')


def _acceptance(primitive, refs):
    return dict(status=UNKNOWN, fail_closed=True, pass_rule=UNKNOWN, fail_rule=UNKNOWN,
                unknown_rule='Do not advance without independent, reviewed mechanism evidence.',
                roi='main_view' if primitive else UNKNOWN, references=refs,
                min_consecutive_frames=UNKNOWN, min_duration_ms=UNKNOWN, failure_reason=UNKNOWN)


def build_pack(args):
    analysis = args.analysis_dir.resolve()
    source = args.video.resolve()
    pack_path = args.output.resolve()
    frame_dir = args.frames_dir.resolve()
    if any(p.is_relative_to(root) for p in (pack_path, frame_dir) for root in (analysis, source.parent)):
        raise ValueError('outputs must be outside input directories')
    rows = [json.loads(line) for line in (analysis/'steps.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    rows.sort(key=lambda row: _step_bounds(row)[0])
    if not rows:
        raise ValueError('no chapter/step metadata')
    candidate = dict(item.split(':', 1) for item in args.candidate)
    ids = {r['id'] for r in rows}
    if (len(ids) != len(rows) or len(candidate) != len(args.candidate) or set(candidate)-ids
            or any(p not in PRIMITIVES for p in candidate.values())):
        raise ValueError('invalid or duplicate step/candidate (use NODE:navigate|interact|device_aim)')
    if args.focus_refs and (args.focus_node not in candidate or args.focus_start_ms is None):
        raise ValueError('operator references need a selected --focus-node and focus range')
    if args.ref_observation and (len(args.ref_observation) != 3 or not args.focus_refs):
        raise ValueError('supply exactly three --ref-observation entries for --focus-refs')
    focus_span = (args.focus_start_ms, args.focus_end_ms) if args.focus_start_ms is not None else None
    if focus_span and not 0 <= focus_span[0] < focus_span[1]:
        raise ValueError('invalid focus range')
    if args.focus_refs and sorted(set(args.focus_refs)) != list(args.focus_refs):
        raise ValueError('operator reference timestamps must be distinct and increasing')
    transcript = read_transcript(args.transcript)
    startups = {r['id']: (lo, min(hi, lo+2000)) for r in rows if candidate.get(r['id']) == 'navigate'
                for lo, hi in [_step_bounds(r)]}
    store = FrameStore(frame_dir, pack_path.parent)
    meta, cuts, focus, startup_refs = scan_video(source, store, args.scan_interval_ms,
                                                  focus_span, args.focus_step_ms, startups)
    duration = meta['time']['end_ms']
    if transcript and transcript[-1]['start_ms'] > duration:
        raise ValueError('external transcript has cues outside source timeline')
    chapters, nodes = [], []

    def gap(lo, hi):
        chapters.append({'id': f'gap-{lo}', 'time': span(lo, hi), 'title': UNKNOWN,
                         'author_bar': {'raw_text': UNKNOWN, 'state': UNKNOWN, 'source': UNKNOWN,
                                        'is_completion_evidence': False, 'frame': UNKNOWN}})

    edge = 0
    for row in rows:
        node_id = row['id']
        lo, hi = _step_bounds(row)
        if not edge <= lo < hi <= duration:
            raise ValueError(f'{node_id}: invalid or overlapping chapter interval {lo}..{hi} for {duration}ms')
        if lo > edge:
            gap(edge, lo)
        edge = hi
        chapter_id = f'chapter-{node_id}'
        compound = row.get('quest/objective') or {}
        title = row.get('objective') or compound.get('objective') or UNKNOWN
        primitive = candidate.get(node_id)
        legacy = sorted((r for r in row['evidence_frames'] if lo <= round(1000*r['time_seconds']) <= hi),
                        key=lambda r: r['time_seconds'])
        if len(legacy) > 3 and not primitive:
            legacy = [legacy[0], legacy[len(legacy)//2], legacy[-1]]
        refs = [store.legacy(analysis, item) for item in legacy]
        dense = [r for r in focus['frames'] if lo <= r['time_ms'] <= hi] if focus != UNKNOWN else []
        refs += startup_refs.get(node_id, [])
        refs = sorted({r['path']: r for r in refs}.values(), key=lambda r: (r['time_ms'], r['source']))
        bta = reference_candidates(dense if dense else refs, cuts, focus,
                                   args.focus_refs if node_id == args.focus_node else (),
                                   args.ref_observation if node_id == args.focus_node else (),
                                   fps=meta['fps']) if primitive else reference_candidates([], cuts, focus,
                                                                                           fps=meta['fps'])
        rep = bta['target'] if bta['target'] != UNKNOWN else refs[len(refs)//2] if refs else UNKNOWN
        image = store.image(rep) if rep != UNKNOWN else Image.new('RGB', (meta['width'], meta['height']))
        regions = layout_regions(np.asarray(image))
        raw = _ocr(image, _region_box(regions, 'chapter_bar'), args.ocr and rep != UNKNOWN)
        chapter = {'id': chapter_id, 'time': span(lo, hi), 'title': title,
                   'author_bar': {'raw_text': raw, 'state': UNKNOWN, 'frame': rep,
                                  'source': UNKNOWN if raw == UNKNOWN else 'chapter_bar_ocr_unverified',
                                  'is_completion_evidence': False}}
        chapters.append(chapter)
        subtitle = _ocr(image, _region_box(regions, 'subtitle'), args.ocr and bool(primitive) and rep != UNKNOWN)
        interact = UNKNOWN
        if args.ocr and primitive:
            # Try sequence endpoints too: F is commonly hidden during device aim.
            by_time = {r['time_ms']: r for r in refs if r['source'] == 'legacy_frame_manifest'}
            prompt_refs = [*by_time.values(), *(r for r in (bta['after'], rep) if r != UNKNOWN)]
            for ref in {r['path']: r for r in prompt_refs}.values():
                label = read_f_prompt_text(store.image(ref))
                if label:
                    interact = _point_annotation(label, 'f_prompt_ocr_unverified', ref)
                    break
        speech = [annotation(cue['text'], 'unverified_external',
                             span(max(lo, cue['start_ms']), min(hi, cue['end_ms'])))
                  for cue in transcript if cue['end_ms'] > lo and cue['start_ms'] < hi]
        nav = navigation([(r, store.image(r)) for r in startup_refs.get(node_id, [])], lo, cuts)
        instruction = row.get('path/movement') or row.get('movement') or row.get('path')
        teach = '；'.join(text for text in (instruction, row.get('mechanism_action'), row.get('expected_visible_result')) if text)
        nodes.append({'id': node_id, 'chapter_id': chapter_id, 'time': span(lo, hi), 'evidence_frames': refs,
                      'support': 'needs_review' if primitive else 'unsupported',
                      'support_reason': 'selected Phase 1 candidate; does not grant runtime permission' if primitive
                      else 'indexed only; outside selected Phase 1 capability slice',
                      'auto_extracted': {'regions_at': rep, 'regions': regions, 'navigation': nav,
                                         'speech': speech or UNKNOWN,
                                         'subtitle': _point_annotation(subtitle, 'subtitle_ocr_unverified', rep),
                                         'interact_keywords': [interact['text']] if interact != UNKNOWN else UNKNOWN,
                                         'interact_ocr': interact, 'instruction': annotation(teach, 'legacy_analysis_unverified', span(lo, hi)) if teach else UNKNOWN},
                      'execution': _execution(primitive, title), 'acceptance': _acceptance(primitive, bta),
                      'human_review': dict(status=UNKNOWN, reviewer=UNKNOWN, reviewed_at=UNKNOWN, note=UNKNOWN)})
    if edge < duration:
        gap(edge, duration)
    for i, chapter in enumerate(chapters):
        chapter['previous'] = [chapters[i-1]['id']] if i else []
        chapter['next'] = [chapters[i+1]['id']] if i+1 < len(chapters) else []
    pack = dict(schema_version=2, video=dict(meta, id=args.video_id, source_file=source.name,
                                            sha256=sha256_file(source), scan_interval_ms=args.scan_interval_ms,
                                            source_link=args.source_link or UNKNOWN,
                                            analysis_dir=str(analysis)), 
                cuts=cuts, focus=focus, chapters=chapters, nodes=nodes)
    validate_guide_pack(pack, base_dir=pack_path.parent)
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return pack


def review_markdown(pack):
    lines = [f'# {pack["video"]["id"]} — 人工复核清单', '',
             '此包不授权运行。章节条不是完成证据；未确认的目标、模式和验收结果保持 `unknown`。',
             '时间为视频毫秒；普通扫描为稀疏抽样，未发现切点不等于证明连续。倍速候选仅表示持续运动突增。', '']
    for node in pack['nodes']:
        if node['support'] == 'unsupported':
            continue
        a, b = node['time'].values()
        chapter = next(c for c in pack['chapters'] if c['id'] == node['chapter_id'])
        lines += [f'## {node["id"]} · {chapter["title"]} · {a}–{b} ms', '',
                  '- [ ] 核对章节/字幕 OCR、转写时间与 `[F]` 语义；来源不足时保持未知。',
                  '- [ ] 核对运行前置、恢复锚点、上限、真实模式与独立机制证据。',
                  '- [ ] 比较如下面三种状态，检查密采样上下文，不凭 VLM 自报或章节条晋级。']
        refs = node['acceptance']['references']
        for role in ('before', 'target', 'after'):
            ref = refs[role]
            if ref == UNKNOWN:
                detail = UNKNOWN
            else:
                detail = f'{ref["time_ms"]} ms · [{Path(ref["path"]).name}]({ref["path"]})'
            lines.append(f'  - `{role}`: {detail} · {refs[role+"_observation"]}')
        lines += [f'- 连续性候选：`{refs["continuity"]}`；依据：`{refs["basis"]}`。', '']
    lines += ['## 全片索引', '', '| 节点时间（ms） | 章节 | 支持状态 |', '|---|---|---|']
    states = {n['chapter_id']: n['support'] for n in pack['nodes']}
    for c in pack['chapters']:
        title = c['title'].replace('|', '\\|').replace('\n', ' ')
        lines.append(f'| {c["time"]["start_ms"]}–{c["time"]["end_ms"]} | {title} | {states.get(c["id"], "unknown (index gap)")} |')
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--video-id', required=True)
    parser.add_argument('--source-link')
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames-dir', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--candidate', action='append', default=[], metavar='NODE:PRIMITIVE')
    parser.add_argument('--focus-node')
    parser.add_argument('--focus-start-ms', type=int)
    parser.add_argument('--focus-end-ms', type=int)
    parser.add_argument('--focus-refs', type=int, nargs=3, metavar=('BEFORE', 'TARGET', 'AFTER'))
    parser.add_argument('--ref-observation', action='append')
    parser.add_argument('--scan-interval-ms', type=int, default=500)
    parser.add_argument('--focus-step-ms', type=int, default=250)
    parser.add_argument('--transcript', type=Path)
    parser.add_argument('--ocr', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if (args.focus_start_ms is None) != (args.focus_end_ms is None) or min(args.scan_interval_ms, args.focus_step_ms) < 34:
        parser.error('provide both focus bounds together and intervals of at least 34 ms')
    if (args.review.resolve() == args.output.resolve() or any(args.review.resolve().is_relative_to(root)
            for root in (args.analysis_dir.resolve(), args.video.resolve().parent))):
        parser.error('review output must be distinct and outside input directories')
    try:
        pack = build_pack(args)
        args.review.parent.mkdir(parents=True, exist_ok=True)
        args.review.write_text(review_markdown(pack), encoding='utf-8')
    except (OSError, ValueError, KeyError, av.FFmpegError) as exc:
        print(f'Compilation failed: {exc}', file=sys.stderr)
        return 1
    print(f'Compiled {args.video_id}: {len(pack["chapters"])} chapters, {len(pack["nodes"])} nodes, '
          f'{len(pack["cuts"])} edit candidates → {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
