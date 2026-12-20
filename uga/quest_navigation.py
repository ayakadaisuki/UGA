"""Frame-local quest evidence and the director's named map route."""
from __future__ import annotations

from copy import deepcopy
import math

from .observation import inspect_spatial
from .quest_hud_ocr import read_marker_distance, read_quest_tracker


def quest_direction(frame, *, include_ocr=False, hud=None, quest=None) -> dict:
    """Report screen-relative evidence. No camera or movement instructions."""
    spatial = inspect_spatial(frame, hud=hud, include_compass=False)
    marker = spatial.get('quest_marker') or {}
    visible = bool(marker.get('visible'))
    if include_ocr and quest is None:
        quest = read_quest_tracker(frame)
    quest = quest or {}
    minimap_area = bool(spatial.get('in_quest_area'))
    tracker_area = bool(quest.get('in_quest_area'))
    area = minimap_area or tracker_area
    tracker_m = None if tracker_area else quest.get('distance_m')
    on_screen = visible and not marker.get('direction_only')
    projected_m = marker.get('distance_m') if on_screen else None
    if include_ocr and on_screen and projected_m is None and marker.get('distance_label'):
        projected_m = read_marker_distance(frame, marker['at'])
    source = 'marker' if projected_m is not None else 'tracker' if tracker_m is not None else None
    result = dict(detected=visible, direction=None, xy=None, offscreen=False,
                  distance_m=projected_m if projected_m is not None else tracker_m,
                  distance_source=source, tracker_distance_m=tracker_m, marker_distance_m=projected_m,
                  area=area, in_quest_area=area, minimap_area=minimap_area, tracker_area=tracker_area,
                  different_layer=bool(quest.get('different_layer')))
    notes = []
    if projected_m is not None:
        notes.append(f'徽标{projected_m}米')
    if tracker_m is not None:
        notes.append(f'任务栏{tracker_m}米')
    if tracker_area:
        notes.append('任务栏已到达任务区域')
    if result['different_layer']:
        notes.append('任务栏显示位于其它地图层级')
    if minimap_area:
        notes.append('小地图有任务区域')
    if not visible:
        return dict(result, hint='，'.join(['本帧未检出任务徽标', *notes]))
    arrow = marker.get('arrow_dx_dy')
    offscreen = bool(marker.get('direction_only'))
    if offscreen and arrow:
        x, y = arrow
        directions = ('右', '右下', '下', '左下', '左', '左上', '上', '右上')
        direction = directions[round(math.atan2(y, x) * 4 / math.pi) % 8] if x or y else None
    elif offscreen:
        direction = None
    else:
        direction = {'front_left': '左', 'front_right': '右', 'center': '居中'}.get(marker.get('screen_bearing'))
    hint = ('屏外任务箭头' if offscreen else '任务徽标') + (direction or '方向未知')
    result.update(direction=direction, xy=marker['at'], offscreen=offscreen,
                  elevation=marker.get('elevation'), hint='，'.join([hint, *notes]))
    return result


class QuestDirectionTracker:
    """Keep a single session's adjacent observations, never extrapolate across gaps."""

    def __init__(self):
        self._previous = None

    def update(self, frame, *, include_ocr=False, hud=None, quest=None) -> dict:
        current = quest_direction(frame, include_ocr=include_ocr, hud=hud, quest=quest)
        previous = self._previous
        # The quest text may remain visible when the world diamond goes off camera.
        # Its range has a separate baseline. Never bridge a gap in either source.
        self._previous = deepcopy(current)
        seen = bool(previous and previous['detected'])
        changes = []
        if not current['detected']:
            current['change'] = 'lost' if seen else 'missing'
            if seen:
                changes.append('徽标离开视野或漏检')
        elif not seen:
            current['change'] = 'acquired'
            if previous:
                changes.append('本帧重新检出徽标')
        else:
            current['change'] = 'steady' if current == previous else 'changed'
            current['delta_xy'] = [round(a - b, 4) for a, b in zip(current['xy'], previous['xy'])]
            if (current['direction'], current['offscreen']) != (previous['direction'], previous['offscreen']):
                changes.append('上帧' + ('屏外箭头' if previous['offscreen'] else '徽标')
                               + (previous['direction'] or '方向未知'))
            elif not current['offscreen'] and current['delta_xy'][0]:
                dx = current['delta_xy'][0] * 100
                changes.append(f'徽标横移{dx:+.1f}%屏宽（右为正）')
        if previous:
            # A stationary turn can switch between a 79m tracker and an 81m diamond.
            for source, label in (('tracker', '任务栏'), ('marker', '徽标')):
                field = f'{source}_distance_m'
                if current[field] is not None and previous[field] is not None:
                    delta = current[field] - previous[field]
                    current['delta_' + field] = delta
                    if delta:
                        changes.append(f'{label}{delta:+}米')
                    if source == current['distance_source'] == previous['distance_source']:
                        current['delta_distance_m'] = delta
        if changes:
            current['hint'] += '。相邻帧：' + '，'.join(changes)
        return current


def teleport_to_quest(actuator, capture_fn, *, target_name, region=None, expected_area=None,
                      navigator=None, **kwargs) -> dict:
    """Use the director's guide anchor and the UGA map. World HUD alone cannot prove location."""
    from .map_navigator import CoordinateTeleportNavigator

    if not target_name or not target_name.strip() or target_name.strip() == 'nearest_quest':
        raise ValueError('Supply the named waypoint from the current guide step')
    nav = navigator if navigator is not None else CoordinateTeleportNavigator()
    return nav.execute(actuator, capture_fn, target_name=target_name, region=region,
                       expected_area=expected_area, follow_quest=True, **kwargs)


def waypoint_targets(registry=None) -> dict:
    """Return registered, guide-named anchor profiles (never nearest-icon guesses)."""
    if registry is None:
        from .map_coords import WaypointRegistry
        registry = WaypointRegistry.load()
    return {name: deepcopy(profile) for name, profile in registry.profiles.items()
            if profile.get('point_id')}
