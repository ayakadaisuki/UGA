"""Only the Teplo Oasis statue can be confirmed; no interaction keys."""
import hashlib
import json
import math,time
import cv2
import numpy as np
from PIL import Image
from .oasis_chest import ASSETS, asset
from .p28_map_reset import match as stack_match


def scan(im,name,region):
    if im.size!=(1920,1080):return 0.,(0,0)
    x,y,x1,y1=region;g=np.asarray(im.convert('L'))[y:y1,x:x1];tmp=asset(name);_,sc,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(g,tmp,cv2.TM_CCOEFF_NORMED));return float(sc),(x+u,y+v)


def terrain_anchor(im):
    """Fit the full Teplo Oasis map scene, refusing sparse/ambiguous matches.

    The former 64px coast strip is low-information and cannot cover map zooms.
    This uses a frozen, successful full-map view as reference and a similarity
    transform, then checks inlier coverage, spatial extent, scale, rotation, and
    residual before returning the independently measured statue click point.
    """
    size = getattr(im, 'size', None)
    if (not isinstance(size, tuple) or len(size) != 2 or size[0] < 640
            or size[1] < 360 or abs(size[0] / size[1] - 16 / 9) > .025):
        return None
    # The reset runner is single-threaded; seed its process-local RANSAC once per fit.
    cv2.setRNGSeed(0)
    query = np.asarray(im.convert('L').resize((1920, 1080), Image.Resampling.LANCZOS))[90:990, 170:1750]
    try:
        metadata = json.loads((ASSETS / 'oasis-map-reference.json').read_text(encoding='utf-8'))
        digest = hashlib.sha256((ASSETS / 'oasis-map-reference.png').read_bytes()).hexdigest()
        if digest != metadata.get('reference_sha256'):
            return None
        reference = asset('oasis-map-reference.png')
    except (OSError, ValueError):
        return None
    if reference.shape != (900, 1580):
        return None
    sift = cv2.SIFT_create(contrastThreshold=.02)
    ref_points, ref_desc = sift.detectAndCompute(reference, None)
    qry_points, qry_desc = sift.detectAndCompute(query, None)
    if ref_desc is None or qry_desc is None or len(ref_desc) < 120:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio_matches(first, second):
        result = {}
        for pair in matcher.knnMatch(first, second, k=2):
            if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance:
                result[pair[0].queryIdx] = pair[0].trainIdx
        return result
    forward = ratio_matches(ref_desc, qry_desc)
    backward = ratio_matches(qry_desc, ref_desc)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    if len(pairs) < 120:
        return None
    src = np.float32([ref_points[a].pt for a, _ in pairs])
    dst = np.float32([qry_points[b].pt for _, b in pairs])
    matrix, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
        maxIters=5000, confidence=.995, refineIters=10)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    inlier = mask.reshape(-1).astype(bool)
    count = int(inlier.sum())
    if count < 120:
        return None
    coverage = count / len(ref_desc)
    inlier_ratio = count / len(pairs)
    span = np.ptp(src[inlier], axis=0) if count else np.zeros(2)
    residual = np.linalg.norm(src[inlier] @ matrix[:, :2].T + matrix[:, 2] - dst[inlier], axis=1)
    scale = float(np.linalg.norm(matrix[:, 0]))
    rotation = float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0])))
    query_span = span * scale
    if (count < 120 or coverage < .06 or inlier_ratio < .55
            or query_span[0] < .20 * reference.shape[1]
            or query_span[1] < .20 * reference.shape[0]
            or not .50 <= scale <= 3.50 or abs(rotation) > 1.5
            or not np.isfinite(residual).all() or float(np.median(residual)) > .8):
        return None
    ref_click=np.asarray(metadata.get('reference_click_xy'),dtype=float)
    if (ref_click.shape != (2,) or not np.isfinite(ref_click).all()
            or not 0 <= ref_click[0] < reference.shape[1]
            or not 0 <= ref_click[1] < reference.shape[0]):
        return None
    click = matrix[:, :2] @ ref_click + matrix[:, 2] + np.asarray([170.0, 90.0])
    if not (170 <= click[0] < 1750 and 90 <= click[1] < 990):
        return None
    return {'score': float(coverage), 'coverage': float(coverage),
            'inliers': count, 'mutual_matches': len(pairs),
            'inlier_ratio': float(inlier_ratio), 'span': span.astype(float).tolist(),
            'residual_px': float(np.median(residual)), 'scale': scale,
            'rotation_deg': rotation, 'xy': click.astype(float).tolist(),
            'matrix': matrix.astype(float).tolist()}


def reset(d,capture,loc,cfg,out,*,recover_map_scale=False):
    rows=[]; geo=cfg['reference_geometry'];end=time.monotonic()+22
    def guard():
        if d.stop_requested() or not d.is_target_active() or time.monotonic()>end:raise RuntimeError('focus/F8/timeout')
    def click(x,y):guard();d.click_at(x/1920,y/1080);time.sleep(.60)
    def check(im,label,region,limit):
        score,pt=scan(im,label,region);rows.append([label,round(score,3),pt]);
        if score<limit:raise RuntimeError('map mismatch: '+label)
        return pt
    im=None
    try:
        guard();im=capture();f=loc.fix(im,geometry=geo)
        if not f or math.hypot(*f.offset)>cfg['travel_limit_px']:raise RuntimeError('expected oasis world')
        guard();d.press('M');time.sleep(.09);d.release_all();time.sleep(.92);im=capture();im.save(out/'map.jpg',quality=88)
        if recover_map_scale:
            anchor=terrain_anchor(im)
            if anchor is None:raise RuntimeError('map mismatch: scale-aware oasis terrain')
            rows.append(['oasis-terrain', {key: round(value, 4) if type(value) is float else value
                                             for key, value in anchor.items() if key != 'matrix'}])
            x,y=anchor['xy'];click(round(x),round(y));im=capture()
        else:
            x,y=check(im,'oasis-map.png',(120,100,1700,1000),.91);click(x+244,y+99);im=capture()
        score,(x,y)=stack_match(im,'choice',(600,90,1910,1000));rows.append(['stacked',round(score,3)])
        if score>=.91:click(x+100,y+26);im=capture()
        check(im,'oasis-panel.png',(1400,0,1800,190),.95)
        # Identical ice-statue headers dominate a whole-panel match. Require the
        # actual region glyphs independently before clicking the transfer button.
        check(im,'oasis-region.png',(1516,93,1700,145),.94)
        x,y=check(im,'transfer.png',(1520,925,1918,1065),.92);im.save(out/'panel.jpg',quality=88);click(x+55,y+20)
        while time.monotonic()<end:
            guard();im=capture();f=loc.fix(im,geometry=geo)
            if f and math.hypot(*f.offset)<=cfg['start_tolerance_px']:
                time.sleep(.4);return {'ok':True,'ui':rows,'landing':f.as_dict()}
            time.sleep(.2)
        raise RuntimeError('no landing')
    except Exception as exc:
        if im is not None:im.save(out/'reset-failure.jpg',quality=90)
        return {'ok':False,'reason':str(exc),'ui':rows}
    finally:d.release_all()
