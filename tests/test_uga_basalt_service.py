"""Owner/identity/idle and startup contracts. All network, processes and launches are fake."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from scripts.uga_basalt_service import BasaltService, BasaltServiceError, HOST, MODEL, PORT, SCHEMA, _short_path


class Proc:
    def __init__(self, pid, exe, args, born=10):
        self.pid, self._exe, self.args, self.born = pid, str(exe), args, born
        self.kids, self.alive = [], True
    def create_time(self): return self.born  # Like psutil, value remains cached after exit.
    def exe(self): return self._exe
    def cmdline(self): return list(self.args)
    def children(self, recursive=True): return list(self.kids)
    def is_running(self): return self.alive
    def terminate(self): self.alive = False
    def kill(self): self.alive = False
    def wait(self, timeout=None): return 0


class Ps:
    CONN_LISTEN = 'LISTEN'
    class NoSuchProcess(Exception): pass
    class AccessDenied(Exception): pass
    class TimeoutExpired(Exception): pass
    def __init__(self): self.procs, self.connections = {}, []
    def Process(self, pid):
        if pid not in self.procs or not self.procs[pid].alive: raise self.NoSuchProcess(pid)
        return self.procs[pid]
    def net_connections(self, kind='inet'):
        return [c for c in self.connections if c.pid not in self.procs or self.procs[c.pid].alive]
    def wait_procs(self, procs, timeout=None): return [p for p in procs if not p.alive], [p for p in procs if p.alive]
    def connection(self, pid, status='LISTEN', host=HOST):
        self.connections.append(NS(pid=pid, status=status, laddr=NS(ip=host, port=PORT), raddr=None))


class BasaltServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name); (self.root/'configs').mkdir(); self.exe=self.root/'basalt.exe'; self.exe.touch()
        self.cfg=self.root/'configs/basalt-qwen4-local.json'
        self.cfg.write_text(json.dumps({'version':2, 'models':[{'alias':MODEL, 'model':f'D:/models/{MODEL}-Basalt/{MODEL}-NVFP4.basalt', 'vision':'dynamic'}], 'server':{'host':HOST,'port':PORT}}),encoding='utf8')
        self.ps=Ps(); self.lumine=False; self.calls=[]; self.unload_code=200
        self.health={'service':'basalt','status':'ok','model':MODEL,'images':True,'loaded':True,'loading':False}; self.model_ids=[MODEL]
        self.service=BasaltService(self.root,exe=self.exe,process_api=self.ps,http_request=self.http,short_path=lambda p:_short_path(p) if os.name=='nt' else str(p))
        self.spawn = self.enterContext(patch('scripts.uga_basalt_service.subprocess.Popen', side_effect=AssertionError('unexpected process launch')))
        self.addCleanup(lambda: self.service.log.close() if self.service.log and not self.service.log.closed else None)
    def http(self, method, port, path, timeout=1.5, body=None):
        self.calls.append((method,port,path,body))
        if port==18101:
            if self.lumine: return 200,{'engine':'sash'}
            raise ConnectionRefusedError()
        self.assertEqual(port,PORT)
        if method=='GET' and path=='/health': return 200,dict(self.health)
        if method=='GET' and path=='/v1/models': return 200,{'data':[{'id':m} for m in self.model_ids]}
        if method=='POST' and path=='/unload':
            self.assertEqual(body,{}); self.assertNotIn(('POST',PORT,'/unload',{}),self.calls[:-1]);
            if self.unload_code==200: self.health.update(loaded=False,loading=False)
            return self.unload_code,{'status':'unloaded' if self.unload_code==200 else 'error'}
        self.fail((method,port,path))
    def install(self, *, owner=True, listen=True):
        root=Proc(10,self.exe,[str(self.exe),'serve','--config',str(self.cfg.resolve())]); child=Proc(11,self.exe,['worker'],born=11);root.kids=[child];self.ps.procs.update({10:root,11:child})
        if listen:self.ps.connection(11)
        if owner:self.service._write_owner(root)
        return root, child
    def assert_no_post(self): self.assertFalse(any(row[0]=='POST' for row in self.calls))

    def test_status_distinguishes_loading_unknown_ownership_and_actual_readiness(self):
        root,_=self.install(owner=False);self.health.update(loaded=False,loading=True)
        self.assertEqual(self.service.status()['state'],'loading')
        self.health.update(loaded=True,loading=False); self.assertNotEqual(self.service.status()['state'],'ready')
        self.service._write_owner(root); ok=self.service.status()
        self.assertEqual(ok['state'],'ready');self.assertTrue(ok['ownership_verified']);self.assertFalse(ok['visual_tested']);self.assertEqual(ok['listener_pids'],[11])
        for key,value in [('service','sash'),('status','error'),('images',False),('model','wrong'),('loaded',False)]:
            with self.subTest(key=key),patch.dict(self.health,{key:value}):self.assertNotEqual(self.service.status()['state'],'ready')
        self.model_ids.append('another');self.assertNotEqual(self.service.status()['state'],'ready')
    def test_foreign_listener_without_receipt_is_never_stopped(self):
        self.ps.connection(400)
        with self.assertRaises(BasaltServiceError):self.service.stop()
        self.assert_no_post()
    def test_lumine_blocks_start_before_any_launch(self):
        self.lumine=True
        with self.assertRaisesRegex(BasaltServiceError,'18101|Lumine'):self.service.start()
        self.spawn.assert_not_called()
    def test_unverified_short_path_blocks_start(self):
        self.service.short_path=lambda path:str(path)+' wrong path'
        with self.assertRaises(BasaltServiceError):self.service.start()
        self.spawn.assert_not_called();self.assertFalse(self.service.owner_file.exists())
    def test_reused_pid_or_wrong_argv_cannot_receive_unload(self):
        root,_=self.install();root.born+=1
        with self.assertRaises(BasaltServiceError):self.service.stop()
        root.born-=1;root.args.append('--another-config')
        with self.assertRaises(BasaltServiceError):self.service.stop()
        self.assert_no_post();self.assertTrue(root.alive)
    def test_busy_client_blocks_stop_without_unload(self):
        root,_=self.install();self.ps.connection(55,status='ESTABLISHED')
        with self.assertRaises(BasaltServiceError):self.service.stop()
        self.assert_no_post();self.assertTrue(root.alive)
    def test_only_tcp_listeners_establish_ownership_and_time_wait_is_not_busy(self):
        root,child=self.install();self.ps.connection(0,status='TIME_WAIT');self.ps.connection(77,status='TIME_WAIT')
        self.assertEqual(self.service.status()['listener_pids'],[11]);self.assertEqual(self.service.status()['active_connection_pids'],[])
        stopped=self.service.stop(timeout_s=1);self.assertEqual(stopped['state'],'stopped');self.assertFalse(root.alive or child.alive);self.assertFalse(self.service.owner_file.exists());self.assertEqual(self.calls.count(('POST',PORT,'/unload',{})),1)
    def test_failed_unload_preserves_owner_and_tree(self):
        root,child=self.install();self.unload_code=503
        with self.assertRaises(BasaltServiceError):self.service.stop(timeout_s=1)
        self.assertTrue(root.alive and child.alive and self.service.owner_file.is_file())
    def test_unknown_pid_or_nonloopback_listening_refuses_management(self):
        self.install()
        for pid,host in ((None,HOST),(88,'0.0.0.0')):
            with self.subTest(pid=pid):
                self.ps.connection(pid,host=host)
                with self.assertRaises(BasaltServiceError):self.service.stop()
                self.ps.connections.pop()
        self.assert_no_post()
    def test_dead_owner_foreign_listener_cannot_be_unlinked_or_claimed(self):
        root,child=self.install(); root.alive=child.alive=False;self.ps.connection(201)
        for op in (self.service.stop,self.service.start):
            with self.assertRaises(BasaltServiceError):op(timeout_s=1)
        self.assertTrue(self.service.owner_file.is_file());self.spawn.assert_not_called();self.assert_no_post()
    def test_alive_owner_without_listener_prevents_duplicate_launch(self):
        self.install(listen=False)
        with self.assertRaises(BasaltServiceError):self.service.start(timeout_s=1)
        self.spawn.assert_not_called()
    def test_two_models_do_not_match_pinned_profile(self):
        cfg=json.loads(self.cfg.read_text(encoding='utf8'));cfg['models']*=2;self.cfg.write_text(json.dumps(cfg),encoding='utf8')
        with self.assertRaises(BasaltServiceError):self.service.status()
    def test_start_reuses_only_authenticated_ready_descendant(self):
        self.install();owner=self.service.owner_file.read_bytes();self.assertEqual(self.service.start(timeout_s=1)['state'],'reused');self.assertEqual(owner,self.service.owner_file.read_bytes());self.spawn.assert_not_called();self.assert_no_post()
    def test_new_launch_scopes_environment_and_registers_an_owned_ready_listener(self):
        expected=[str(self.exe),'serve','--config',str(self.cfg.resolve())]
        env0={k:os.environ.get(k) for k in ('TMP','TEMP','TMPDIR','HOME','USERPROFILE')}
        def start(command,**kw):
            self.assertEqual(command,expected);self.assertFalse(kw['shell']);env=kw['env'];self.assertTrue(os.path.samefile(env['TEMP'],self.service.runtime/'tmp'));self.assertEqual(env['TEMP'],env['TMP']);self.assertEqual(env['TEMP'],env['TMPDIR']);self.assertEqual(Path(env['USERPROFILE']),self.service.runtime/'home');self.assertEqual(env['HOME'],env['USERPROFILE']);self.install(owner=False);return NS(pid=10,poll=lambda:None)
        self.spawn.side_effect=start;report=self.service.start(timeout_s=1);self.spawn.assert_called_once();self.assertTrue(report['ownership_verified']);self.assertEqual(report['pid'],10);self.assertEqual(json.loads(self.service.owner_file.read_text(encoding='utf8'))['schema'],SCHEMA);self.assertEqual(env0,{k:os.environ.get(k) for k in env0})

if __name__=='__main__':unittest.main()
