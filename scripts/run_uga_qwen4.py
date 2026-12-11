"""Pinned local Qwen4 follow test lane. No implicit execution, credentials, remote fallback or Lumine2 client."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
PROFILE=ROOT/'configs/qwen4-follow-local.json';MODEL='Qwen4-35B-A3B-Parasyte'

def follow_args(argv):
    from uga.follow_brain import ProviderConfig
    c=ProviderConfig.from_settings(path=PROFILE)
    if c.base_url!='http://127.0.0.1:8090/v1' or c.model!=MODEL or c.api_key:
        raise ValueError('local test profile must select only the loopback Basalt model, without credentials')
    for arg in argv:
        flag=arg.split('=',1)[0]
        if flag=='--' or (flag.startswith('--') and any(k.startswith(flag) for k in ('--backend','--config','--async-perception'))):
            raise ValueError('backend, provider and async mode are pinned in the local test lane')
    return ['follow',*argv,'--backend','servo','--config',str(PROFILE),'--async-perception']

def backend_health(get=None):
    """Query only the pinned native loopback API. A model listing is not loaded weights or tested vision."""
    import http.client,json
    def local(path):
        c=http.client.HTTPConnection('127.0.0.1',8090,timeout=3)
        try:
            c.request('GET',path);r=c.getresponse();data=r.read(65537)
            if r.status!=200 or len(data)>65536:raise ValueError('invalid local response')
            return json.loads(data)
        finally:c.close()
    try:
        read=get or local;h=read('/health');ms=read('/v1/models');ids=[v['id'] for v in ms['data']]
        ready=h.get('service')=='basalt' and h.get('model')==MODEL and h.get('status')=='ok' and h.get('loaded') is True and h.get('images') is True and ids==[MODEL]
        return {'ready':ready,'provider':'native_basalt','model_list_matches':ids==[MODEL],'weights_loaded':h.get('loaded') is True,'images_enabled':h.get('images') is True,'vision_test_in_this_probe':False}
    except (OSError,http.client.HTTPException,KeyError,TypeError,ValueError,AttributeError):
        return {'ready':False,'provider':'native_basalt','error':'local_status_unavailable','vision_test_in_this_probe':False}

def main(argv=None):
    import json
    from uga.__main__ import main as uga_main
    raw=list(sys.argv[1:] if argv is None else argv)
    try:args=follow_args(raw)
    except (ValueError,RuntimeError) as e:print(str(e),file=sys.stderr);return 2
    modes=[a.split('=',1)[0] for a in raw if a.startswith('--')]
    pre=any('--preflight'.startswith(a) for a in modes)
    runtime=any(any(k.startswith(a) for k in ('--target','--image','--execute')) for a in modes)
    if '--help' not in raw and '-h' not in raw and (runtime or pre):
        state=backend_health()
        if pre or not state['ready']:print(json.dumps(state,ensure_ascii=False));return 0 if state['ready'] else 1
    return uga_main(args)

if __name__=='__main__':raise SystemExit(main())
