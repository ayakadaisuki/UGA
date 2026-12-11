"""Isolated GameWorld #18 episode; never focuses a window or sends desktop input."""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
GAME = '18_minecraft-clone-glm'
ASSETS = ROOT / 'references/GameWorld-Games/benchmark' / GAME
CLOCK = ROOT / 'references/GameScaling/evaluation/bench_eval/gameworld/env/browser_scripts/dynamic_speed_control.js'
ORIGIN = 'http://gameworld.test'
URL = ORIGIN + '/index.html'
SIZE = (854, 480)
# These bindings belong ONLY to this ephemeral game, not to WindowsKeyboard.
KEYS = {'W': 'KeyW', 'A': 'KeyA', 'S': 'KeyS', 'D': 'KeyD', 'Up': 'ArrowUp', 'Left': 'ArrowLeft',
        'Down': 'ArrowDown', 'Right': 'ArrowRight', 'Space': 'Space', 'E': 'KeyE',
        **dict(zip(('one', 'two', 'three', 'four', 'five'), ('1', '2', '3', '4', '5')))}
MOVE_KEYS = frozenset(('W', 'A', 'S', 'D', 'Up', 'Left', 'Down', 'Right', 'Space'))
SLOTS = ('one', 'two', 'three', 'four', 'five')

# Only documented GameWorld evaluation API and the visible HUD are read back.
# This evidence is NOT sent to the policy, which only sees the RGB frames.
_WITNESS = '''() => {
 const s = window.gameAPI.getState(), p = s.game_state.player, i = s.game_state.inventory;
 const visible = id => { const e=document.querySelector(id); return !!(e && e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden'); };
 const slots = Array.from(document.querySelectorAll('#hotbar .hotbar-slot'));
 return {game:s.gameId, seed:s.seed, status:s.status, terminal:s.terminal.isTerminal,
  frozen:window.__isGamePaused(), clock_ms:s.timestampMs, position:[p.x,p.y,p.z],
  angles:[p.yaw,p.pitch], slot:i.selected_slot, held_item:i.selected_item,
  highlighted:slots.findIndex(e=>e.classList.contains('selected')), slot_count:slots.length,
  inventory:visible('#inventory-screen'), menu:visible('#pause-menu') || visible('#main-menu'),
  locked:p.is_locked, crosshair:visible('#crosshair'), needs_click:visible('#click-to-play'),
  hp:p.health, hunger:p.hunger, health_icons:document.querySelectorAll('#health-bar .heart').length,
  hunger_icons:document.querySelectorAll('#hunger-bar > *').length,
  aimed_block:s.metrics.targeted_block_type, total_items:s.metrics.items_total};
}'''


def scene(state):
    if state['game'] != GAME or not state['frozen'] or state['terminal'] or state['menu']:
        return 'unknown'
    if state['inventory'] and state['status'] == 'paused':
        return 'inventory'
    if (state['status'] == 'playing' and state['locked'] and state['crosshair']
            and not state['inventory'] and not state['needs_click']):
        return 'world'
    return 'unknown'


def check_policy(phase, state, chunk):
    """Reject the entire block, never mask off forbidden keys or mouse inputs."""
    current = scene(state)
    allowed = {'walk': MOVE_KEYS, 'hotbar': SLOTS, 'inventory': ('E',)}[phase]
    if current != 'world' and not (phase == 'inventory' and current == 'inventory'):
        raise ValueError('scene_not_admitted')
    if any(k not in allowed for group in chunk.steps for k in group):
        raise ValueError('key_outside_phase')
    x, y, z = chunk.mouse
    if phase == 'walk':
        from .gs_protocol import check_movement
        check_movement(chunk)
    if z or (phase != 'walk' and (x or y)):
        raise ValueError('mouse_outside_phase')
    if phase != 'walk':
        # At most one press and one release. Holding a slot or E over adjacent
        # bins is a single key-down, never a sequence of menu toggles.
        pulses = [(k, n) for n, group in enumerate(chunk.steps) for k in group
                  if n == 0 or k not in chunk.steps[n-1]]
        if len(pulses) > 1:
            raise ValueError('multiple_ui_presses')


def verify(phase, before, after, chunk):
    keys = {k for group in chunk.steps for k in group}
    dx, dz = (after['position'][i] - before['position'][i] for i in (0, 2))
    distance = math.hypot(dx, dz)
    result = {'horizontal_distance': round(distance, 4), 'movement': 'unknown',
              'look': 'unknown', 'ui': 'unknown'}
    if after['terminal'] or before['seed'] != after['seed']:
        return result
    if phase == 'walk' and scene(after) == 'world':
        if keys & (MOVE_KEYS - {'Space'}) and distance >= .05:
            result['movement'] = 'confirmed'
        if any(chunk.mouse[:2]) and max(abs(a-b) for a,b in zip(before['angles'],after['angles'])) > .001:
            result['look'] = 'confirmed'
    if phase == 'hotbar' and len(keys) == 1 and scene(after) == 'world':
        slot = SLOTS.index(next(iter(keys)))
        if after['slot'] == slot == after['highlighted'] and before['slot'] != slot:
            result['ui'] = 'hotbar_selection_confirmed'
    if phase == 'inventory' and keys == {'E'} and {scene(before),scene(after)} == {'world','inventory'}:
        result['ui'] = 'inventory_open_confirmed' if after['inventory'] else 'inventory_close_confirmed'
    return result


class Episode:
    def __init__(self, page):
        self.page = page

    def witness(self):
        if self.page.url != URL:
            raise RuntimeError('unexpected_page')
        return self.page.evaluate(_WITNESS)

    def apply(self, phase, expected, chunk):
        fresh = self.witness()
        if fresh != expected:
            raise ValueError('stale_frame')
        check_policy(phase, fresh, chunk)
        held = set()
        page = self.page
        try:
            page.evaluate('window.__resumeGame()')
            start = time.monotonic()
            x, y, _ = chunk.mouse
            if x or y:
                w, h = SIZE
                page.mouse.move(w/2, h/2)
                page.mouse.move(round(w/2 + x*w/1000), round(h/2 + y*h/1000))
            for n, group in enumerate(chunk.steps):
                wanted = set(group)
                for k in sorted(held - wanted):
                    page.keyboard.up(KEYS[k]); held.remove(k)
                for k in sorted(wanted - held):
                    held.add(k)  # even an interrupted down must attempt a release
                    page.keyboard.down(KEYS[k])
                time.sleep(max(0, start + (n+1)*.2/6 - time.monotonic()))
            return round((time.monotonic()-start)*1000, 1)
        finally:
            try:
                failed = False
                for k in sorted(held):
                    try:
                        page.keyboard.up(KEYS[k])
                    except Exception:
                        failed = True
                if failed:
                    raise RuntimeError('unconfirmed_key_release')
            finally:
                page.evaluate('window.__pauseGame()')


@contextmanager
def open_episode(seed=42, browser_executable=None):
    from playwright.sync_api import sync_playwright
    if not (ASSETS / 'index.html').is_file() or not CLOCK.is_file():
        raise FileNotFoundError('Missing GameWorld #18 assets or upstream clock; see experiment guide.')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=browser_executable,
                                     chromium_sandbox=True, args=['--mute-audio'])
        try:
            ctx = browser.new_context(viewport=dict(zip(('width', 'height'), SIZE)), service_workers='block',
                                      accept_downloads=False)
            # Local route fulfillment: no HTTP listener or access to unrelated local files.
            files = {f'/{p.name}': p for p in ASSETS.iterdir() if p.suffix in {'.js', '.html'} and p.is_file()}
            def route(req):
                target = urlsplit(req.request.url)
                if req.request.method == 'GET' and target.scheme == 'http' and target.netloc == 'gameworld.test' and target.path in files:
                    req.fulfill(path=str(files[target.path]), content_type='text/html' if target.path.endswith('.html') else 'application/javascript')
                else:
                    req.abort()
            ctx.route('**/*', route)
            ctx.add_init_script(CLOCK.read_text(encoding='utf-8').replace('__INITIAL_SPEED_MULTIPLIER__', '1'))
            # This snapshot auto-starts at load. A second gameAPI.init({seed})
            # resets the world, but leaves the old canvas at the top of the
            # viewport and the active renderer below it. Seed the provided
            # bootstrap, then use non-resetting public init and check the view.
            ctx.add_init_script("if (location.origin === 'http://gameworld.test') "
                                f"sessionStorage.setItem('gameworld:{GAME}:pending-seed',{int(seed)!r});")
            page = ctx.new_page()
            page.set_default_timeout(10000)
            page.goto(URL, wait_until='load', timeout=40000)
            result = page.evaluate('window.gameAPI.init({})')
            if result.get('ok') is not True or page.evaluate('window.gameAPI.getState().seed') != seed:
                raise RuntimeError('game_seed_or_init_failed')
            page.wait_for_function("window.gameAPI.getState().status === 'playing'")
            visible_renderer = page.evaluate('''() => { const c=document.querySelectorAll('#game-container > canvas');
                if(c.length !== 1) return false; const r=c[0].getBoundingClientRect();
                return r.top === 0 && r.left === 0 && r.width === innerWidth && r.height === innerHeight; }''')
            if not visible_renderer:
                raise RuntimeError('active_world_canvas_not_in_viewport')
            # Settle the spawn, then freeze both the scene and the game clock.
            page.wait_for_timeout(500)
            page.evaluate('window.__pauseGame()')
            yield Episode(page), browser.version
        finally:
            browser.close()
