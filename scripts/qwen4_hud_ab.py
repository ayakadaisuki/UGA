"""Compare only the presence of a native task-text crop; fixed real images and loopback, never a controller."""
from pathlib import Path
import argparse,base64,hashlib,io,json,statistics,sys,time
import requests
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uga.qwen4_hud import TASK_ROI,task_detail
from uga.session import new_run
BASE=ROOT/'artifacts/follow-validation-20261210';URL='http://127.0.0.1:8090';MODEL='Qwen4-35B-A3B-OBLITERATED'
CASES=(('wall','ground-trials/step-b16_25b2/after.jpg',False,71),('mirror','far-relay-run/follow-9xew6oud/003-current.jpg',True,87),('area','ab-v1/b/follow-4qd3ae6b/001-current.jpg',False,None))
PROMPT='只读这张游戏画面，是否明确显示由 F 键和文字「使用」组成的交互行？左侧任务标题下如有黄色米数请抄为整数。只输出 JSON：f_use 为布尔值，distance_m 为整数或 null。'

def part(im):
    buf=io.BytesIO();im.save(buf,format='JPEG',quality=91);return {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')}}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/qwen4-hud-ab');a=ap.parse_args();o=new_run(a.output_dir,'hud');s=requests.Session();s.trust_env=False
    h=s.get(URL+'/health',timeout=3,allow_redirects=False);h.raise_for_status();j=h.json();assert j.get('service')=='basalt' and j.get('model')==MODEL and j.get('loaded') is True and j.get('images') is True
    report={'mode':'paired_archived_real_images','varies':'only an extra unmarked native-pixel crop from SAME image','roi':TASK_ROI,'model':MODEL,'enable_thinking':False,'temperature':0,'game_input':False,'rows':[]}
    def save():(o/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    for i,(name,p,f,dist) in enumerate(CASES):
        src=BASE/p
        with Image.open(src) as source:im=source.convert('RGB')
        full=im.copy();full.thumbnail((1152,704));both=[part(full),part(task_detail(im))];sha=hashlib.sha256(src.read_bytes()).hexdigest()
        for mode in (('full','detail') if i%2==0 else ('detail','full')):
            body={'model':MODEL,'temperature':0,'max_tokens':90,'enable_thinking':False,'stream':False,'response_format':{'type':'json_object'},'messages':[{'role':'user','content':[{'type':'text','text':PROMPT},*both[:1 if mode=='full' else 2]]}]};row={'case':name,'arm':mode,'source':p,'source_sha256':sha,'expected':{'f_use':f,'distance_m':dist},'correct':False};t=time.monotonic()
            try:
                y=s.post(URL+'/v1/chat/completions',json=body,timeout=(3,45),allow_redirects=False);row['http']=y.status_code;y.raise_for_status();v=y.json();choice=v['choices'][0];obj=json.loads(choice['message']['content']);row['answer']={k:obj.get(k) for k in ('f_use','distance_m') if obj.get(k) is None or type(obj[k]) in (int,bool)};row['correct']=set(obj)=={'f_use','distance_m'} and obj['f_use'] is f and type(obj['distance_m'])==type(dist) and obj['distance_m']==dist;row['finish']=choice.get('finish_reason');row['prompt_tokens']=v.get('usage',{}).get('prompt_tokens')
            except (requests.RequestException,ValueError,AttributeError,KeyError,TypeError) as e:row['error']=type(e).__name__
            row['ms']=round((time.monotonic()-t)*1000);report['rows'].append(row);save();print(name,mode,row.get('answer'),row['correct'],row['ms'],flush=True)
    report['summary']={k:{'correct':sum(x['correct'] for x in report['rows'] if x['arm']==k),'n':len(CASES),'median_ms':statistics.median(x['ms'] for x in report['rows'] if x['arm']==k)} for k in ('full','detail')};save();print(o,report['summary'])
if __name__=='__main__':main()
