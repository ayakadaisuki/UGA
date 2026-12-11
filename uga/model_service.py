"""Discover/start a local-only vision server without changing another process.

Weights and llama.cpp remain separately installed assets. The GUI reuses an
already healthy endpoint and owns only a process it started itself.
"""
from __future__ import annotations
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .planner import _port


class LocalVisionService:
    def __init__(self, workspace=None):
        self.root = Path(workspace or (Path(sys.executable).resolve().parents[2] if getattr(sys,'frozen',False)
                                      else Path(__file__).resolve().parents[1]))
        self.process = None
        self.log = None

    @staticmethod
    def ready(base_url='http://127.0.0.1:6657/v1', model='bonsai-2-27b'):
        conn=http.client.HTTPConnection('127.0.0.1',_port(base_url),timeout=1.5)
        try:
            conn.request('GET','/v1/models');response=conn.getresponse()
            raw=response.read(65537)
            if response.status!=200 or len(raw)>65536:return False
            data=json.loads(raw)
            return any(row.get('id')==model for row in data.get('data',[]))
        except (OSError,ValueError,http.client.HTTPException):return False
        finally:conn.close()

    def assets(self):
        roots=[self.root/'runtime/vision',self.root.parent/'Bonsai-2-27B-Uncensored']
        configured=os.environ.get('UGA_VISION_HOME')
        if configured:roots.insert(0,Path(configured))
        for base in roots:
            server=base/'runtime/llama-server.exe'
            model=base/'models/Ternary-Bonsai-2-27B-Uncensored-Heretic-v2-PQ2_0.gguf'
            vision=base/'models/mmproj-Q8_0.gguf'
            if all(p.is_file() for p in (server,model,vision)):return server,model,vision
        raise RuntimeError('未找到本机视觉模型。设置 UGA_VISION_HOME 指向含 runtime 与 models 的本地模型目录，或启动所填地址的视觉服务。')

    def ensure(self, output_dir, *, base_url='http://127.0.0.1:6657/v1',model='bonsai-2-27b',
               cancelled=lambda:False,status=lambda _:None,timeout_s=100):
        if cancelled():raise RuntimeError('cancelled')
        if self.ready(base_url,model):return {'state':'reused','model':model,'base_url':base_url}
        if model!='bonsai-2-27b' or _port(base_url)!=6657:
            raise RuntimeError('自定义视觉服务尚未就绪；请先启动所配置的本机模型。')
        if self.process and self.process.poll() is None:
            raise RuntimeError('本应用的视觉服务仍在启动，请等待。')
        self.close()
        server,weights,vision=self.assets()
        folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
        self.log=(folder/'local-vision-service.log').open('a',encoding='utf-8')
        command=[str(server),'-m',str(weights),'--mmproj',str(vision),'-ngl','999','-c','8192','-np','1',
                 '-fa','on','--cache-type-k','q8_0','--cache-type-v','q8_0','-t','8','--jinja',
                 '--reasoning','off','--temp','0','--host','127.0.0.1','--port','6657','--alias',model,
                 '--offline','--no-webui']
        try:
            self.process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=self.log,stderr=self.log,
                                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=server.parent)
        except OSError:
            self.close();raise
        status('正在加载本机视觉模型；首次加载约需几十秒…')
        start=time.monotonic()
        while time.monotonic()-start<timeout_s:
            if cancelled():self.close();raise RuntimeError('cancelled')
            if self.process.poll() is not None:
                code=self.process.returncode;self.close();raise RuntimeError(f'本机视觉服务退出 {code}；请查看 local-vision-service.log')
            if self.ready(base_url,model):return {'state':'started','pid':self.process.pid,'model':model,'base_url':base_url}
            time.sleep(.35)
        self.close();raise RuntimeError('本机视觉服务启动超时')

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=2)
        self.process=None
        if self.log:self.log.close();self.log=None
