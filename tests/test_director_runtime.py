"""Developer director tests: all native/model operations are mocks."""
from pathlib import Path
import json
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
from uga import director as runtime
from uga.director_protocol import validate_decision


def decision(action='observe', **updates):
    raw=dict(action=action,assessment='synthetic',evidence='synthetic frame',confidence=.9,
        reason='offline test',task=None,controls=[],destination=None,interaction=None,
        expected='fresh observation',max_steps=None)
    raw.update(updates)
    return validate_decision(raw)

class FakeClient:
    def __init__(self,*values):
        self.values=iter(values); self.last_metadata={'status':200};self.calls=[]
    def decide(self,*args,**kwargs):
        self.calls.append((args,kwargs)); return next(self.values)

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);image=self.root/'frame.png'
        Image.new('RGB',(96,54),'navy').save(image)
        self.obs={'pid':12,'hwnd':34,'path':str(image),'observed_at':time.time(),
                  'sha256':runtime.digest(image),'size':[96,54]}
        self.meta=self.root/'observation.json'; runtime.save_json(self.meta,self.obs)
        self.registry=self.root/'registry.json';runtime.save_json(self.registry,{'version':1,'destinations':{},'interactions':{}})
        self.block=self.root/'old-ownership-block.json';self.block.write_text('historic unknown')
        self.patches=[patch.object(runtime,'ROOT',self.root),patch.object(runtime,'OWNERSHIP_BLOCK',self.block)]
        for p in self.patches:p.start()
        self.addCleanup(lambda:[p.stop() for p in reversed(self.patches)])
    def prepare(self,value=None):
        client=FakeClient(value or decision())
        with patch('uga.director_kb.search',return_value=[]):
            p=runtime.propose('test',self.meta,self.root/'plan',client=client,registry=self.registry)
        return p,client
    def test_proposal_readonly_and_knowledge_precedes_api(self):
        path,client=self.prepare();raw=runtime.load_json(path)
        self.assertFalse(raw['input_sent']);self.assertFalse(raw['requires_independent_review'])
        self.assertIn('knowledge',client.calls[0][1]);self.assertFalse((path.parent/'approval.json').exists())
    def test_execute_without_approval_or_consumption_ledger(self):
        path,_=self.prepare()
        with patch('uga.director_native.capture',return_value=self.obs):
            report=runtime.load_json(runtime.execute(path))
        self.assertFalse(report['input_sent']);self.assertTrue(report['ownership_known'])
        self.assertFalse((path.parent/'approval.json').exists());self.assertFalse((path.parent/'consumed.json').exists())
        self.assertEqual('historic unknown',self.block.read_text())
    def test_repeated_explicit_runs_get_distinct_receipts(self):
        path,_=self.prepare()
        with patch('uga.director_native.capture',return_value=self.obs):
            one=runtime.execute(path);two=runtime.execute(path)
        self.assertNotEqual(one,two);self.assertTrue(one.exists());self.assertTrue(two.exists())
    def test_compatibility_approval_has_no_supervisor_or_expiry_gate(self):
        path,_=self.prepare()
        self.assertEqual(path,runtime.approve(path,review='',supervisor='developer'))
        self.assertFalse((path.parent/'approval.json').exists())
    def test_compatibility_validation_does_not_require_approval_hash(self):
        path,_=self.prepare();raw=runtime.load_json(path);raw['decision']['reason']='edited'
        runtime.save_json(path,raw,exclusive=False)
        self.assertEqual('edited',runtime.validate_proposal(path)[1].reason)
    def test_old_observation_timestamp_is_configurable_not_authorization(self):
        self.obs['observed_at']=time.time()-10000;runtime.save_json(self.meta,self.obs,exclusive=False)
        path,_=self.prepare()
        self.assertEqual(path,runtime.approve(path))
    def test_image_identity_is_still_validated(self):
        path,_=self.prepare();Path(self.obs['path']).write_bytes(b'changed')
        with self.assertRaises(runtime.DirectorRuntimeError):runtime.validate_proposal(path)
    def test_registry_identity_still_validated(self):
        path,_=self.prepare();runtime.save_json(self.registry,{'version':99},exclusive=False)
        with self.assertRaises(runtime.DirectorRuntimeError):runtime.validate_proposal(path)
    def test_readonly_checkpoint_cannot_send_input(self):
        path,_=self.prepare(decision('checkpoint'))
        with patch('uga.director_native.capture') as capture,self.assertRaises(runtime.DirectorRuntimeError):
            runtime.execute(path)
        capture.assert_not_called()
    def test_direct_failure_is_not_replayed_and_does_not_make_global_gate(self):
        path,_=self.prepare(decision('direct',controls=[{'op':'walk','keys':['w'],'seconds':.1}]))
        with patch('uga.director_native.capture',return_value=self.obs),patch('uga.director_native.direct',side_effect=RuntimeError('offline')) as direct:
            with self.assertRaises(RuntimeError):runtime.execute(path)
        direct.assert_called_once();self.assertEqual('historic unknown',self.block.read_text())
        reports=list((path.parent/'executions').glob('*/execution.json'))
        self.assertEqual(1,len(reports));self.assertFalse(runtime.load_json(reports[0])['retry_allowed'])
    def test_navigation_uses_new_development_runner(self):
        path,_=self.prepare(decision('navigate',task='short objective',max_steps=3))
        terminal=self.root/'report.json';runtime.save_json(terminal,{'inputs_released_at_stop':True,'actions_uncertain':0,'actions_sent':1})
        with patch('uga.director_native.capture',return_value=self.obs),patch('scripts.director_newapi_lumine2.run_session',return_value=terminal) as run:
            result=runtime.load_json(runtime.execute(path))
        self.assertEqual('short objective',run.call_args.kwargs['task'])
        self.assertTrue(result['ownership_known']);self.assertEqual(1,result['navigation']['actions_sent'])
    def test_worker_environment_does_not_forward_remote_key(self):
        env=runtime.lumine_worker_environment({'MODEL_API_KEY':'must-not-reach-worker','MODEL_API_URL':'https://remote.invalid/v1'})
        self.assertEqual('',env['MODEL_API_KEY']);self.assertEqual(runtime.LUMINE_MOTOR_API_URL,env['MODEL_API_URL'])

if __name__=='__main__':unittest.main()
