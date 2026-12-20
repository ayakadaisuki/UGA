"""Low-round-trip MCP interface. The calling harness is the director."""
from __future__ import annotations

import base64
import io
import time

from .live_director import COMMIT, REVISION, RIVER, open_session
from .camera_actions import CAMERA_PROFILES, camera_intent
from .mcp_transport import cancellation_event

_OPS = ('open', 'view', 'status', 'delegate', 'takeover', 'native', 'teleport', 'close')
_TEXT = {'type': 'string'}
_FLAG = {'type': 'boolean'}
_COUNT = {'type': 'integer', 'minimum': 0}
_FIELDS = {
    'op': {'type': 'string', 'enum': list(_OPS)},
    'target': dict(_TEXT, description='PID:0xHWND. Omit to open the only visible game.'),
    'task': _TEXT, 'focus_once': _FLAG, 'follow_guide': _TEXT, 'follow_block': _TEXT,
    'objective': dict(_TEXT, description='Local instruction sent to native Lumine2.'),
    'steps': dict(_COUNT, description='Director-selected native observations. 0 runs until interrupted.'),
    'replies': {'type':'array', 'items':_TEXT, 'minItems':1,
                'description':'For native or takeover. One original-format action block per item; mouse header is a named camera action plus wheel and is expanded at the native parser boundary.'},
    'camera_profile': {'type':'string', 'enum':list(CAMERA_PROFILES),
                       'description':'Camera calibration view: world exploration or device aiming. Select for every action run.'},
    'target_name': _TEXT, 'region': _TEXT, 'expected_area': _TEXT,
    'since': dict(_COUNT, description='Event cursor, defaults to last returned cursor.'),
    'image': dict(_TEXT, enum=['preview', 'full', 'path', 'none'],
                  description='Preview JPEG plus local full image path by default. none skips capture.'),
    'ocr': dict(_FLAG, description='Read HUD text on this frame.'),
    'compare': dict(_FLAG, description='Estimate displacement from previous director frame.'),
    'reference_index': dict(_COUNT, description='Append this guide reference to the current image.'),
    'landmark': _TEXT, 'expected': _TEXT, 'observed': _TEXT,
    'progress_note': dict(_TEXT, description='Your latest summary of verified route progress and remaining work. Retained until you revise it.'),
}
LIVE_TOOL = {'name': 'uga_live', 'description': (
    'Preferred native director. open selects game + gets HUD/image. delegate starts Lumine2 asynchronously, '
    'view monitors frame/quest/actions. takeover or any direct action interrupts it immediately. '
    'native and takeover with replies submit the replies directly in place of the model. '
    'Both models use named camera actions; specify camera_profile as world or device for each action run. '
    'takeover alone only reclaims control. teleport uses guide target_name. '
    'status skips capture. close releases inputs. No director API key needed.'),
    'inputSchema': {'type': 'object', 'properties': _FIELDS, 'required': ['op'], 'additionalProperties': False}}


def image_block(image, preview=True):
    if preview and image.width > 960:
        from PIL import Image
        image = image.resize((960, round(image.height*960/image.width)), Image.Resampling.BILINEAR)
    stream = io.BytesIO()
    image.save(stream, format='JPEG', quality=76 if preview else 91)
    return {'type': 'image', 'mimeType': 'image/jpeg',
            'data': base64.b64encode(stream.getvalue()).decode('ascii')}


def dispatch(session, arguments, *, cancel=None):
    """Input vocabulary shared with the API client. The upstream client owns parsing."""
    op = arguments['op']
    action, context = None, {}
    if op == 'takeover' and 'replies' in arguments:
        # A single ownership change. Preserve every supplied block, in order.
        context['requested_op'] = op
        op = 'native'
    if op == 'native':
        action = {'replies': arguments['replies']}
    elif op == 'teleport':
        action = {'target_name': arguments['target_name'], 'region': arguments.get('region'),
                  'expected_area': arguments.get('expected_area')}
    details = {k: arguments[k] for k in ('steps', 'objective', 'landmark', 'expected', 'observed', 'camera_profile')
               if k in arguments}
    if cancel is None:
        cancel = cancellation_event()
    return session.command(op, action=action, cancel=cancel, **details, **context)


def _validate(args):
    if args.get('op') not in _OPS:
        raise ValueError(f'expected op from the uga_live enum, got {args.get("op")!r}'[:120])
    if args.keys() - _FIELDS.keys():
        raise ValueError('unexpected argument outside the uga_live schema')
    for k, v in args.items():
        spec = _FIELDS[k]
        if type(v) is not {'string': str, 'integer': int, 'boolean': bool, 'array': list}[spec['type']]:
            raise ValueError(f'invalid type for {k}')
        if k == 'replies' and (not v or not all(isinstance(item, str) for item in v)):
            raise ValueError('expected native reply strings')
        if k == 'replies':
            for reply in v:
                camera_intent(reply)
        if ('enum' in spec and v not in spec['enum']) or ('minimum' in spec and v < spec['minimum']):
            raise ValueError(f'invalid {k}')
    op = args['op']
    if op == 'native' and 'replies' not in args:
        raise ValueError('native requires replies')
    if 'replies' in args and op not in ('native', 'takeover'):
        raise ValueError('use native or takeover to submit replies')
    if op == 'delegate' and not args.get('objective', '').strip():
        raise ValueError('delegate requires objective')
    if op == 'teleport' and args.get('target_name', '').strip() in ('', 'nearest_quest'):
        raise ValueError('teleport requires a named target_name from waypoints')


class LiveMCP:
    def __init__(self, controller, factory=open_session):
        self.controller, self.factory = controller, factory
        self.session = None
        self.cursor = 0

    def close(self):
        if self.session is None:
            return {'active': False, 'already_closed': True, 'movement_revision': REVISION}
        result = self.session.close()
        self.session = None
        self.cursor = 0
        return result

    def _open(self, args):
        if self.session or self.controller.session:
            raise RuntimeError('this connection already owns a session')
        target = args.get('target')
        if not target:
            windows = self.controller.list_game_windows()['windows']
            if len(windows) != 1:
                return {'active': False, 'windows': windows, 'movement_revision': REVISION,
                        'message': 'open requires one visible game or an explicit target'}
            target = windows[0]['target']
        self.controller.select_game_target(target)
        task = args.get('task', '')
        guide = args.get('follow_guide') or (RIVER if '不可使一切江河干涸' in task else None)
        self.session = self.factory(target, task=task, follow_guide=guide,
                                    focus_once=args.get('focus_once', True),
                                    camera_profile=args.get('camera_profile', 'world'))

    def call(self, args):
        _validate(args)
        start = time.perf_counter()
        data, images = self._call(args)
        data['service_ms'] = round((time.perf_counter()-start)*1000, 2)
        return data, images

    def _call(self, args):
        op = args['op']
        if op == 'close':
            return self.close(), []
        if op == 'status' and self.session is None:
            return {'active': False, 'movement_revision': REVISION, 'held_inputs': [],
                    'upstream': COMMIT, 'model_sources':['director','lumine2']}, []
        if op == 'open':
            result = self._open(args)
            if result:
                return result, []
        session = self.session
        if not session:
            raise RuntimeError('call uga_live open on this MCP connection first')
        try:
            if 'follow_block' in args:
                session.route.select(args['follow_block'])
            if 'progress_note' in args:
                session.note_progress(args['progress_note'])
            result = None
            if op not in ('open', 'view', 'status'):
                result = dispatch(session, args)
            mode = args.get('image', 'preview')
            since = args.get('since', self.cursor)
            blocks = []
            if mode == 'none' or op == 'status':
                data = session.status(since)
            else:
                data, image = session.observe(since=since, ocr=args.get('ocr', True),
                    compare=args.get('compare', True), full=op == 'open')
                data['local_image'] = {'kind': 'live', 'path': data['path']}
                if mode != 'path':
                    blocks.append(image_block(image, preview=mode == 'preview'))
                if 'reference_index' in args:
                    ref = session.route.reference(args['reference_index'])
                    data['second_image_reference'] = ref
                    if ref['available'] and mode != 'path':
                        from PIL import Image
                        with Image.open(ref['path']) as source:
                            blocks.append(image_block(source.convert('RGB')))
            if result is not None:
                data['result'] = result
            self.cursor = data['cursor']
            return data, blocks
        except Exception as exc:
            if op == 'open':
                self.close()
            elif locals().get('result') is not None:
                # Never ask a caller to replay a command following a capture failure.
                return dict(session.status(since), result=result, observation_error=str(exc)), []
            raise
