import json
import tempfile
import unittest
from pathlib import Path
from uga.director_config import load_settings
from uga.follow_brain import FollowBrain, FollowBrainError, Frame, ProviderConfig


class BasaltProfileTests(unittest.TestCase):
    def test_native_option_is_opt_in_and_does_not_change_schema(self):
        p=Path(__file__).resolve().parents[1]/'configs/qwen4-follow-local.json'
        cfg=ProviderConfig.from_settings(path=p)
        self.assertIs(cfg.enable_thinking,False)
        payloads=[]
        def transport(method,endpoint,path,body,key,timeout,maximum):
            payloads.append(json.loads(body))
            reply={'frame_id':'x','observation':'unknown','confidence':0.1,'target_object':None,'walkable_points':[],'action':{'kind':'stop'},'evidence':{}}
            return json.dumps({'choices':[{'message':{'content':json.dumps(reply)}}]}).encode()
        for profile in (cfg,ProviderConfig('http://127.0.0.1:3425/v1','legacy')):
            actual=FollowBrain(profile,transport=transport).decide(Frame('x',b'\xff\xd8' + b'x'*64 + b'\xff\xd9'))
            self.assertEqual(actual.action,{'kind':'stop'})
        self.assertIs(payloads[0]['enable_thinking'],False)
        self.assertNotIn('enable_thinking',payloads[1])
        self.assertEqual(payloads[0]['response_format'],{'type':'json_object'})

    def test_probe_rejects_listing_without_weight_or_vision_readiness(self):
        from scripts.run_uga_qwen4 import MODEL,backend_health
        ok={'service':'basalt','model':MODEL,'status':'ok','loaded':True,'images':True}
        for changes,ready in (({},True),({'loaded':False},False),({'images':False},False),({'service':'sash'},False)):
            r=backend_health(lambda p:dict(ok,**changes) if p=='/health' else {'data':[{'id':MODEL}]})
            self.assertIs(r['ready'],ready);self.assertFalse(r['vision_test_in_this_probe'])
        self.assertFalse(backend_health(lambda p: {'data':[]})['ready'])

    def test_test_lane_pins_transport_and_never_enables_input_implicitly(self):
        from scripts.run_uga_qwen4 import follow_args
        a=follow_args(['--image','saved.jpg'])
        self.assertIn('--async-perception',a);self.assertIn('servo',a);self.assertNotIn('--execute',a)
        for args in (['--backend=lumine2'],['--conf','elsewhere'],['--back','direct'],['--']):
            with self.assertRaises(ValueError):follow_args(args)

    def test_plain_follow_preview_is_local_and_does_not_contact_a_server(self):
        import contextlib, io
        from unittest.mock import patch
        from uga.__main__ import main
        output = io.StringIO()
        with patch('socket.socket.connect', side_effect=AssertionError('preview contacted network')), contextlib.redirect_stdout(output):
            self.assertEqual(main(['follow', '--start', 'river-copy-two-land']), 0)
        preview = json.loads(output.getvalue())
        self.assertEqual(preview['model']['base_url'], 'http://127.0.0.1:8090/v1')
        self.assertEqual(preview['model']['model'], 'Qwen4-35B-A3B-Parasyte')
        self.assertIs(preview['input_sent'], False)

    def test_a_saved_frame_cannot_be_tagged_as_a_live_window(self):
        import argparse, contextlib, io
        from uga.follow_cli import add_arguments
        parser = argparse.ArgumentParser(); add_arguments(parser)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(['--image', 'saved.jpg', '--target', '123:0xABC'])

    def test_async_replaces_exactly_one_waiting_frame_and_rejects_stale_scope(self):
        from threading import Event
        from uga.follow_async import FollowAsync, FollowAsyncError
        busy, release = Event(), Event()
        ran = []
        def first():
            busy.set()
            if not release.wait(4): raise RuntimeError('fixture barrier timeout')
            return 'first'
        p = FollowAsync()
        try:
            def offer(i, f): return p.submit(window='window-A', segment='block', frame_id=i, work=f)
            a = offer('a', first)
            self.assertTrue(busy.wait(2))
            b = offer('b', lambda: ran.append('superseded'))
            c = offer('c', lambda: ran.append('latest') or 'latest')
            with self.assertRaises(FollowAsyncError): p.result(b, timeout=.5)
            self.assertFalse(ran); self.assertEqual(p.snapshot()['queue_replaced'], 1)
            release.set(); self.assertEqual(p.result(a, timeout=2, current_frame_id='a'), 'first')
            self.assertEqual(p.result(c, timeout=2, current_window='window-A', current_segment='block', current_frame_id='c'), 'latest')
            self.assertEqual(ran, ['latest'])
            for overrides in ({'current_window':'other'}, {'current_segment':'later'}, {'current_frame_id':'d'}, {'focus_lost': lambda:True}):
                with self.assertRaises(FollowAsyncError): p.result(c, **overrides)
            p.invalidate('physical_action')
            with self.assertRaises(FollowAsyncError): p.result(c, current_frame_id='c')
        finally:
            release.set(); p.close()

    def test_native_option_rejects_remote_legacy_and_nonbool(self):
        for url,model,value in [('https://example.com/v1','Qwen4-test',False),('http://127.0.0.1:8090/v1','other',False),('http://127.0.0.1:8090/v1','Qwen4-test',0)]:
            with self.assertRaises(FollowBrainError):ProviderConfig(url,model,enable_thinking=value)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'local.json';p.write_text(json.dumps({'version':1,'base_url':'http://127.0.0.1:8090/v1','model':'Qwen4-test','api_key_dpapi':'','enable_thinking':'false'}),encoding='utf8')
            with self.assertRaises(RuntimeError):load_settings(p)
