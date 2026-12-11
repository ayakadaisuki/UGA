"""Hidden oasis referee for model search; observations only, no action API.

The reference images, expected position and prompt glyphs NEVER reach the policy.
These are arena-specific safety/acceptance criteria, not general chest detection.
The stricter existing closed-body matcher is retained, including dark-frame misses.
"""
from copy import deepcopy

from .oasis_chest import feature_fit, marker, text_prompt


FORWARD_MARKER_CENTER_TOLERANCE_PX = 192


class OasisSearchWitness:
    def __init__(self, locator, config):
        self.locator = locator
        self.config = deepcopy(config)
        if self.config.get('allow_interact') is not False:
            raise ValueError('only no-interaction arena configurations are accepted')
        self.previous = None

    def __call__(self, frame, held):
        if held:
            return {'safe': False, 'reason': 'keys_not_released'}
        cfg = self.config
        fix = self.locator.fix(frame, geometry=cfg['reference_geometry'])
        pos = tuple(fix.offset) if fix is not None else None
        if pos is not None:
            self.previous = pos
        prompt, glyphs = text_prompt(frame)
        target_marker = marker(frame, cfg.get('marker', 'marker.png'))
        marker_x = target_marker.get('xy', [None])[0] if isinstance(target_marker, dict) else None
        marker_centered = (type(marker_x) is int
                           and abs(marker_x - frame.width // 2) <= FORWARD_MARKER_CENTER_TOLERANCE_PX)
        forward_gate_reason = 'advisory_only'
        forward_gate = marker_centered
        body = None
        if prompt:
            body = (feature_fit(frame, 'closed-body.png', (70, 95), n_min=10,
                                region=(200, 310, 1630, 985)) or
                    feature_fit(frame, 'closed-body-mid.png', (35, 44), n_min=8,
                                region=(200, 310, 1630, 985)))
        result = {'safe': True, 'candidate': bool(prompt),
                  'arrived': bool(prompt and body), 'prompt': prompt, 'glyphs': glyphs,
                  'body': body, 'target_marker': target_marker,
                  'forward_gate': forward_gate, 'forward_gate_reason': forward_gate_reason}
        if pos is not None:
            result['position'] = list(pos)
        return result
