"""Bounded Genshin travel proposals for one tracked marker, with no I/O.

Feed new, semantically labelled world observations (not pixel-change scores).
Only record a proposal after its exact chunk has been sent. Use no key carry,
recheck focus/deadline before dispatch, and release held keys when stopping.
A near marker is a handoff, NOT evidence that a quest or interaction finished.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .gs_protocol import Chunk

_DIRECTIONS = ('forward', 'left', 'right', 'backward')
_MODES = ('unknown', 'ground', 'falling', 'gliding', 'climbing', 'swimming')
_KEYS = dict(zip(_DIRECTIONS, ('W', 'A', 'D', 'S'), strict=True))
_IDLE = ((),) * 6
_CHUNKS = {'wait': Chunk(0, 0, 0, _IDLE),
           'look_left': Chunk(-85, 0, 0, _IDLE), 'look_right': Chunk(85, 0, 0, _IDLE),
           'jump': Chunk(0, 0, 0, (('Space',), (), (), (), (), ())),
           **{f'move_{d}': Chunk(0, 0, 0, ((k,),) * 5 + ((),)) for d, k in _KEYS.items()}}


@dataclass(frozen=True, slots=True)
class TravelObservation:
    """One fresh sample; direction names are camera-relative and expire with the frame.

    world means confirmed, playable overworld (never a menu/dialogue/unknown).
    distance_m must refer to the same tracked marker throughout this policy.
    landing_direction identifies a visible reachable bank/ledge, not just open sky.
    glide_requested asserts unlocked glider AND suitable takeoff/deployment cues.
    Missing labels are unknown, not inferred from elapsed time or action receipts.
    """
    frame_id: int
    world: bool = False
    mode: str = 'unknown'
    distance_m: float | None = None
    stamina: float | None = None
    safe_directions: tuple[str, ...] = ()
    landing_direction: str | None = None
    glide_requested: bool = False

    def __post_init__(self) -> None:
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError('frame_id must be a nonnegative integer')
        if type(self.world) is not bool or type(self.glide_requested) is not bool:
            raise ValueError('world and glide_requested must be boolean')
        if self.mode not in _MODES:
            raise ValueError('unknown movement mode')
        for name, ceiling in (('distance_m', 1_000_000), ('stamina', 1)):
            v = getattr(self, name)
            if v is not None and (type(v) not in (int, float) or not 0 <= v <= ceiling or not isfinite(v)):
                raise ValueError(f'invalid {name}')
        dirs = self.safe_directions
        if (type(dirs) not in (tuple, list) or any(d not in _DIRECTIONS for d in dirs)
                or len(set(dirs)) != len(dirs)):
            raise ValueError('safe_directions must contain distinct known directions')
        object.__setattr__(self, 'safe_directions', tuple(dirs))
        if self.landing_direction is not None and self.landing_direction not in _DIRECTIONS:
            raise ValueError('unknown landing direction')


FREE_ACTIONS = ('move_forward', 'move_left', 'move_right', 'move_backward', 'jump', 'look_left', 'look_right')


def free_menu(action_ids=FREE_ACTIONS):
    """Bounded menu for operator-selected model-decided travel; wait is added separately."""
    return tuple(_CHUNKS[a] for a in action_ids)


@dataclass(frozen=True, slots=True)
class TravelDecision:
    frame_id: int
    intent: str
    reason: str
    action_ids: tuple[str, ...]
    terminal: bool = False

    @property
    def action_id(self) -> str:
        """Conservative deterministic default; the model may pick another listed option."""
        return self.action_ids[0]

    @property
    def choices(self) -> tuple[Chunk, ...]:
        """Singleton means wait locally; multi-option menus fit GameScalingClient GBNF."""
        return tuple(_CHUNKS[a] for a in self.action_ids)

    def action_for(self, chunk: Chunk) -> str:
        for action in self.action_ids:
            if chunk == _CHUNKS[action]:
                return action
        raise ValueError('chunk outside this travel decision')


class TravelPolicy:
    """Single owner, one marker/segment; start a new policy after an explicit handoff."""

    def __init__(self, *, max_steps: int = 160, near_m: float = 3,
                 stall_after: int = 4, max_recoveries: int = 2, max_glide_attempts: int = 2):
        for value, upper in ((max_steps, 1000), (stall_after, 20), (max_recoveries, 8),
                             (max_glide_attempts, 5)):
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError('travel budget out of range')
        if type(near_m) not in (int, float) or not 0 <= near_m <= 30:
            raise ValueError('invalid near-marker threshold')
        self._limit, self._near, self._stall_after = max_steps, near_m, stall_after
        self._recovery_limit, self._glide_limit = max_recoveries, max_glide_attempts
        self._frame = -1
        self._steps = self._quiet = self._recoveries = 0
        self._attempts = {'takeoff': 0, 'deploy_glider': 0}
        self._recheck = None
        self._resting = False
        self._last_direction: str | None = None
        self._baseline: float | None = None
        self._motion_pending = False
        self._current: TravelDecision | None = None
        self._obs: TravelObservation | None = None
        self._stopped: TravelDecision | None = None

    def step(self, observation: TravelObservation) -> TravelDecision:
        o = observation
        if not isinstance(o, TravelObservation):
            raise TypeError('expected a TravelObservation')
        if self._stopped is not None:
            return self._stopped
        if o.frame_id <= self._frame:
            raise ValueError('new travel observation must have an increasing frame_id')
        self._frame, self._obs, self._current = o.frame_id, o, None
        self._steps += 1

        def offer(intent, reason, *actions, terminal=False):
            ids = tuple(dict.fromkeys((*actions, 'wait')))
            self._current = TravelDecision(o.frame_id, intent, reason, ids, terminal)
            if terminal:
                self._stopped = self._current
            return self._current

        # Only compare the marker after an admitted translation on ground. Camera
        # turns, proposals, animations and a single rounded reading are not motion.
        pending, self._motion_pending = self._motion_pending, False
        if self._steps > self._limit:
            return offer('stop', 'step_budget', terminal=True)
        if not o.world or o.distance_m is None:
            self._baseline, self._quiet = None, 0
            return offer('observe', 'world_or_marker_unconfirmed')
        if o.mode == 'ground' and o.distance_m <= self._near:
            return offer('handoff', 'near_marker', terminal=True)
        if o.mode == 'ground' and pending and self._baseline is not None:
            if o.distance_m <= self._baseline - 1:
                self._quiet, self._baseline = 0, o.distance_m
            else:
                self._quiet += 1
        if o.stamina is not None:
            if o.stamina <= 1/3:
                self._resting = True
            elif o.stamina >= 0.55:
                self._resting = False

        # Save energy or come ashore; never toggle the glider closed, dismount
        # blindly, or spend stamina hoping to find a safe landing on a later frame.
        landing = f'move_{o.landing_direction}' if o.landing_direction else None
        if o.mode in ('gliding', 'climbing', 'swimming'):
            if landing:
                return offer('seek_landing', 'visible_reachable_footing', landing)
            return offer('observe', 'safe_landing_unconfirmed')
        if o.mode == 'unknown':
            return offer('observe', 'footing_unconfirmed', 'wait', 'look_left', 'look_right')
        if o.mode == 'ground' and self._resting:
            return offer('rest', 'low_stamina_or_recovery_unconfirmed')
        if o.mode == 'falling' or o.glide_requested:
            # A jump is not proof of falling and Space can close an open wing.
            # Budget takeoff and deployment separately: even the final allowed
            # launch must leave a deployment available if falling is then seen.
            stage = 'deploy_glider' if o.mode == 'falling' else 'takeoff'
            if not (o.glide_requested and landing and o.stamina is not None and o.stamina >= 0.60):
                return offer('observe', 'glide_conditions_unconfirmed')
            if o.mode == 'ground' and o.landing_direction not in o.safe_directions:
                return offer('observe', 'safe_takeoff_unconfirmed')
            if self._recheck == stage:
                self._recheck = None
                return offer('observe', 'recheck_glider_state')
            if (self._attempts[stage] >= self._glide_limit
                    or self._attempts['deploy_glider'] >= self._glide_limit):
                return offer('stop', 'glide_budget', terminal=True)
            return offer(stage, 'observed_fall' if o.mode == 'falling' else 'confirmed_launch', 'jump')

        directions = tuple(d for d in _DIRECTIONS if d in o.safe_directions)
        if self._quiet >= self._stall_after:
            if self._recoveries >= self._recovery_limit:
                return offer('stop', 'recovery_budget', terminal=True)
            alternatives = [f'move_{d}' for d in directions if d != self._last_direction]
            if not alternatives:
                return offer('recover', 'look_for_safe_detour', 'look_left', 'look_right')
            # Vary the preferred side between retries, but never invent safe ground.
            i = self._recoveries % len(alternatives)
            return offer('recover', 'marker_not_getting_closer', *(alternatives[i:] + alternatives[:i]))
        if not directions:
            return offer('observe', 'route_unconfirmed', 'wait', 'look_left', 'look_right')
        return offer('walk', 'confirmed_short_step', *(f'move_{d}' for d in directions))

    def record_sent(self, decision: TravelDecision, chunk: Chunk) -> None:
        """Commit the exact dispatched candidate once, never a preview/refusal/proposal."""
        if decision is not self._current or self._obs is None or decision.terminal:
            raise ValueError('not a current executable travel decision')
        action = decision.action_for(chunk)
        if decision.intent == 'recover' and action != 'wait':
            self._recoveries += 1
            self._quiet = 0 if action.startswith('move_') else self._stall_after
        if decision.intent in ('takeoff', 'deploy_glider') and action == 'jump':
            self._attempts[decision.intent] += 1
            self._recheck = decision.intent
        if self._obs.mode == 'ground' and action.startswith('move_'):
            self._last_direction = action.removeprefix('move_')
            self._motion_pending = True
            if self._baseline is None or self._quiet == 0:
                self._baseline = self._obs.distance_m
        self._current = None
