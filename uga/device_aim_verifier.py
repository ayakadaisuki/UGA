"""Conservative device-aim alignment suggestions and independent optical verification."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .guide_pack_runtime import VerificationResult, VerificationState


def _rgb(image):
    if hasattr(image, 'convert'):
        return np.asarray(image.convert('RGB'))
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError('expected RGB image')
    return arr[..., :3].astype(np.uint8, copy=False)


def _roi(image, box=None):
    h, w = image.shape[:2]
    if box is None:
        # Full-frame retained: crop only for computation. Exclude top-left overlay,
        # subtitle and lower chapter strip; keep the central gameplay scene.
        box = (int(.28*w), int(.10*h), int(.94*w), int(.78*h))
    x0, y0, x1, y1 = (int(v) for v in box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('ROI must be within the original frame')
    return image[y0:y1, x0:x1]


@dataclass(frozen=True)
class AlignmentSuggestion:
    confidence: float
    matched_keypoints: int
    dx_norm: float | None
    dy_norm: float | None
    scene_matched: bool
    suggested_action: str
    reason: str


class DeviceAimAligner:
    """Recommend reacquisition or small look adjustments; never sends input."""
    def __init__(self, *, min_matches=12, min_inliers=8, min_confidence=.42):
        self.min_matches = int(min_matches)
        self.min_inliers = int(min_inliers)
        self.min_confidence = float(min_confidence)

    def suggest(self, reference, live, *, roi=None) -> AlignmentSuggestion:
        ref_full = _rgb(reference)
        live_full = _rgb(live)
        if live_full.shape[:2] != ref_full.shape[:2]:
            rh, rw = ref_full.shape[:2]
            live_full = cv2.resize(
                live_full,
                (rw, rh),
                interpolation=cv2.INTER_AREA if live_full.shape[1] >= rw else cv2.INTER_CUBIC,
            )
        ref = _roi(ref_full, roi)
        cur = _roi(live_full, roi)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
        cur_gray = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
        orb = cv2.ORB_create(nfeatures=1400, scaleFactor=1.2, nlevels=8, fastThreshold=10)
        kp1, des1 = orb.detectAndCompute(ref_gray, None)
        kp2, des2 = orb.detectAndCompute(cur_gray, None)
        if des1 is None or des2 is None or len(kp1) < self.min_matches or len(kp2) < self.min_matches:
            return AlignmentSuggestion(0., 0, None, None, False, 'reacquire', 'insufficient_features')
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des1, des2, k=2)
        good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < .72*n.distance]
        if len(good) < self.min_matches:
            return AlignmentSuggestion(0., len(good), None, None, False, 'reacquire', 'insufficient_matches')
        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.5, maxIters=2000,
                                                     confidence=.99)
        n_inliers = int(inliers.sum()) if inliers is not None else 0
        if matrix is None or n_inliers < self.min_inliers:
            return AlignmentSuggestion(0., n_inliers, None, None, False, 'reacquire', 'ransac_unstable')
        dx = float(np.median((p2-p1)[inliers.ravel() > 0, 0]) / max(1, ref.shape[1]))
        dy = float(np.median((p2-p1)[inliers.ravel() > 0, 1]) / max(1, ref.shape[0]))
        inlier_ratio = n_inliers / len(good)
        coverage = min(1., n_inliers / 30.)
        confidence = round(.65*inlier_ratio + .35*coverage, 3)
        matched = confidence >= self.min_confidence
        action = 'reacquire' if not matched else 'hold' if abs(dx)+abs(dy) < .025 else 'nudge_look'
        return AlignmentSuggestion(confidence, n_inliers, round(dx, 4), round(dy, 4), matched,
                                   action, 'stable_ransac' if matched else 'low_alignment_confidence')


class OpticalRefractionVerifier:
    """Fail-closed stateful verifier requiring independent directional beam evidence.

    Pass requires explicit device_aim state, a matched open scene, valid pre/post
    references, and a bright directional component newly present beyond the target.
    Thresholds are candidates; calibrate against independent held-out footage.
    """
    def __init__(self, *, min_consecutive_frames=3, min_bright_pixels=90,
                 max_dark_ratio=.78, min_scene_confidence=.35,
                 max_frame_gap_ms=3000, before_path=None, target_path=None):
        if min_consecutive_frames < 2:
            raise ValueError('min_consecutive_frames must be >= 2')
        self.min_consecutive_frames = int(min_consecutive_frames)
        self.min_bright_pixels = int(min_bright_pixels)
        self.max_dark_ratio = float(max_dark_ratio)
        self.min_scene_confidence = float(min_scene_confidence)
        self.before_path = before_path
        self.target_path = target_path
        self.max_frame_gap_ms = int(max_frame_gap_ms)
        self._streak = 0
        self._last_signature = None
        self._last_timestamp_ms = None

    @staticmethod
    def _bright_map(rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        # Cyan/blue-white or gold-white luminous beam colors; high saturation
        # yellow alone is rejected to avoid HUD and chapter annotations.
        value = hsv[..., 2]
        blue = (hsv[..., 0] >= 75) & (hsv[..., 0] <= 112) & (hsv[..., 1] >= 45) & (value >= 190)
        white = (hsv[..., 1] <= 100) & (value >= 225)
        gold = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 60) & (value >= 220)
        return (blue | white | gold).astype(np.uint8)

    def reset(self):
        self._streak = 0
        self._last_signature = None
        self._last_timestamp_ms = None

    def verify(self, frame, *, mode_state, hud=None, before=None, target=None,
               roi=None, scene_matched=None, scene_confidence=None,
               cut_detected=False, occlusion=None, timestamp_ms=None):
        reasons, evidence = [], {}
        if mode_state != 'device_aim':
            self.reset()
            return VerificationResult(VerificationState.FAIL, ('mode_invalid',), {}, 0,
                                      scene_matched, False, False)
        hud = hud or {}
        if hud.get('f_prompt_visible') is True or hud.get('device_aim_visible') is False:
            self.reset()
            return VerificationResult(VerificationState.FAIL, ('interaction_prompt_or_mode_exit',), {}, 0,
                                      scene_matched, False, False)
        if cut_detected or occlusion is True:
            self.reset()
            return VerificationResult(VerificationState.UNKNOWN,
                ('cut_or_occlusion',), {}, 0, scene_matched, True, False)
        gap_reset = False
        if timestamp_ms is not None:
            if type(timestamp_ms) is not int or timestamp_ms < 0:
                self.reset()
                return VerificationResult(VerificationState.UNKNOWN, ('invalid_timestamp',), {}, 0,
                                          scene_matched, True, False)
            if self._last_timestamp_ms is not None:
                delta_ms = timestamp_ms - self._last_timestamp_ms
                if delta_ms <= 0 or delta_ms > self.max_frame_gap_ms:
                    self._streak = 0
                    self._last_signature = None
                    gap_reset = True
            self._last_timestamp_ms = timestamp_ms
        if before is None or target is None:
            self.reset()
            return VerificationResult(VerificationState.UNKNOWN, ('missing_before_or_target_reference',), {}, 0,
                                      scene_matched, True, False)
        live_rgb = _roi(_rgb(frame), roi)
        before_rgb = _roi(_rgb(before), roi)
        target_rgb = _roi(_rgb(target), roi)
        ref_h, ref_w = before_rgb.shape[:2]
        if min(ref_h, ref_w, *live_rgb.shape[:2], *target_rgb.shape[:2]) <= 0:
            self.reset()
            return VerificationResult(VerificationState.UNKNOWN, ('roi_shape_mismatch',), {}, 0,
                                      scene_matched, True, False)
        ref_aspect = ref_w / ref_h
        def compatible_aspect(image):
            h, w = image.shape[:2]
            aspect = w / h
            return abs(aspect - ref_aspect) / ref_aspect < 0.10
        if not compatible_aspect(live_rgb) or not compatible_aspect(target_rgb):
            self.reset()
            return VerificationResult(VerificationState.UNKNOWN, ('roi_shape_mismatch',), {}, 0,
                                      scene_matched, True, False)
        if live_rgb.shape[:2] != before_rgb.shape[:2]:
            live_rgb = cv2.resize(live_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA
                                  if live_rgb.shape[1] >= ref_w else cv2.INTER_CUBIC)
        if target_rgb.shape[:2] != before_rgb.shape[:2]:
            target_rgb = cv2.resize(target_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA
                                    if target_rgb.shape[1] >= ref_w else cv2.INTER_CUBIC)
        gray = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2GRAY)
        dark_ratio = float((gray < 28).mean())
        before_bright, target_bright = self._bright_map(before_rgb), self._bright_map(target_rgb)
        live_bright = self._bright_map(live_rgb)
        new_map = (target_bright > before_bright).astype(np.uint8)
        # Remove components that are not elongated or whose extent is not
        # directionally beyond the high-energy target interaction zone.
        count, labels, stats, centers = cv2.connectedComponentsWithStats(new_map, 8)
        candidates = []
        h, w = new_map.shape
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            x, y, cw, ch = (int(stats[idx, k]) for k in range(4))
            extent = max(cw, ch) / max(1, min(cw, ch))
            if area >= self.min_bright_pixels and extent >= 2.0:
                candidates.append((idx, area, x, y, cw, ch))
        if candidates:
            # Keep only dominant directional delta components so minor emitter-beam
            # edge shifts between before/target cannot masquerade as a new refraction.
            max_area = max(item[1] for item in candidates)
            dominant_floor = max(self.min_bright_pixels, int(0.45 * max_area))
            candidates = [item for item in candidates if item[1] >= dominant_floor]
        # Live must preserve a meaningful portion of that directional structure.
        best = None
        for idx, area, x, y, cw, ch in candidates:
            component = labels == idx
            visible = int(np.logical_and(component, live_bright > 0).sum())
            ratio = visible / max(1, area)
            if ratio >= .58 and (best is None or visible > best['visible_pixels']):
                best = {'target_delta_pixels': area, 'visible_pixels': visible,
                        'visibility_ratio': round(ratio, 3), 'bbox': [x, y, x+cw, y+ch],
                        'elongation': round(float(max(cw, ch)/max(1,min(cw,ch))), 2),
                        'match_mode': 'exact_overlap'}
        if best is None and candidates:
            # Camera pitch/yaw in live gameplay can shift the refracted beam by
            # several percent relative to the guide frame. Search a bounded band
            # around each dominant target delta for an orientation-matched new
            # elongated beam that is absent from the unhit before reference.
            pad_x, pad_y = int(0.12 * w), int(0.18 * h)
            for idx, area, x, y, cw, ch in candidates:
                is_horiz = cw >= ch
                x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
                x1, y1 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
                # Reject if the unhit before reference already has a same-orientation
                # beam of comparable scale in this band.
                bc, _, bs, _ = cv2.connectedComponentsWithStats(before_bright[y0:y1, x0:x1], 8)
                present_in_before = False
                for bi in range(1, bc):
                    ba = int(bs[bi, cv2.CC_STAT_AREA])
                    bw, bh = int(bs[bi, 2]), int(bs[bi, 3])
                    bext = max(bw, bh) / max(1, min(bw, bh))
                    if (bw >= bh) == is_horiz and bext >= 2.5 and ba >= int(0.45 * area) and max(bw, bh) >= int(0.50 * max(cw, ch)):
                        present_in_before = True
                        break
                if present_in_before:
                    continue
                lc, _, ls, _ = cv2.connectedComponentsWithStats(live_bright[y0:y1, x0:x1], 8)
                for li in range(1, lc):
                    la = int(ls[li, cv2.CC_STAT_AREA])
                    lx, ly, lw, lh = (int(ls[li, k]) for k in range(4))
                    lext = max(lw, lh) / max(1, min(lw, lh))
                    if (lw >= lh) == is_horiz and lext >= 2.5 and la >= int(0.55 * area) and max(lw, lh) >= int(0.55 * max(cw, ch)):
                        if best is None or la > best['visible_pixels']:
                            best = {
                                'target_delta_pixels': area,
                                'visible_pixels': la,
                                'visibility_ratio': round(min(1.0, la / max(1, area)), 3),
                                'bbox': [x0 + lx, y0 + ly, x0 + lx + lw, y0 + ly + lh],
                                'elongation': round(float(lext), 2),
                                'match_mode': 'shifted_band_orientation',
                            }
        evidence.update(dark_ratio=round(dark_ratio, 3), directional_feature=best)
        signature = (round(float(np.mean(gray)), 1), int(live_bright.sum()),
                     tuple(best['bbox']) if best else None)
        if self._last_signature is not None:
            delta = abs(signature[0] - self._last_signature[0])
            if delta > 75:
                self.reset()
                return VerificationResult(VerificationState.UNKNOWN, ('abrupt_frame_change',), evidence, 0,
                                          scene_matched, True, False)
        self._last_signature = signature
        if scene_matched is not True or (scene_confidence is not None and scene_confidence < self.min_scene_confidence):
            self._streak = 0
            reasons.append('scene_not_independently_matched')
        elif dark_ratio >= self.max_dark_ratio:
            self._streak = 0
            reasons.append('dark_occlusion_or_wall')
        elif best is None:
            self._streak = 0
            reasons.append('no_new_directional_refraction')
        else:
            self._streak += 1
            reasons.append('directional_refraction_candidate')
        if gap_reset:
            reasons.append('non_contiguous_observations_streak_reset')
        evidence['consecutive_frames'] = self._streak
        if reasons[0] == 'directional_refraction_candidate' and self._streak >= self.min_consecutive_frames:
            return VerificationResult(VerificationState.PASS, tuple(reasons), evidence, self._streak,
                                      True, True, True)
        if reasons[0] in {'dark_occlusion_or_wall', 'no_new_directional_refraction'}:
            state = VerificationState.FAIL
        else:
            state = VerificationState.UNKNOWN
        if state == VerificationState.UNKNOWN and self._streak:
            reasons.append('insufficient_consecutive_frames')
        return VerificationResult(state, tuple(reasons), evidence, self._streak,
                                  scene_matched, True, False)
