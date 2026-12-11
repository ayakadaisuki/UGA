"""Audit saved native screenshots; does not grant itself a new live trial."""
import argparse,hashlib,json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from uga.oasis_chest import ROOT,feature_fit,text_prompt,rear_view,sealed_view
from uga.oasis_reset import scan
from uga.guide import load_guide
from uga.minimap import Locator


def audit(root):
    cfg=load_guide(ROOT/'data/guides/oasis-rear-chest-dry.json').source['runtime'];geo=cfg['reference_geometry'];loc=Locator([ROOT/'artifacts/oasis-chests/survey/default.png'],geometry=geo);rows=[]
    for path in sorted(root.glob('trial-*')):
        d=json.loads((path/'report.json').read_text('utf8'));rc=json.loads((path/'reset.json').read_text('utf8'))
        with Image.open(path/'panel.jpg') as im: label=scan(im,'oasis-region.png',(1516,93,1700,145))[0]
        with Image.open(path/d['sealed_frame']) as im: sealed=sealed_view(im,cfg)
        with Image.open(path/d['rear_frame']) as im: rear=rear_view(im,cfg)
        assert rc['ok'] and d['start_ok'] and label>.94 and sealed and rear['matched']
        ks=d['keys']['windows']; assert d['held_after']==[] and all(k['key']=='W' and k['up'] is not None and k['ms']<800 for k in ks)
        if d['arrived']:
            pos=[]; digests=[]
            for proof in d['proof']:
                p=path/proof;digests.append(hashlib.sha256(p.read_bytes()).hexdigest())
                with Image.open(p) as im:
                    f=loc.fix(im,geometry=geo);pos.append(f.offset);name,_=text_prompt(im)
                    obj=(feature_fit(im,'closed-body.png',(70,95),n_min=10,region=(200,310,1630,985)) or feature_fit(im,'closed-body-mid.png',(35,44),n_min=8,region=(200,310,1630,985)))
                    assert obj and name==cfg['expected_prompt'] and math.dist(f.offset,cfg['terminal_offset'])<=cfg['terminal_tolerance_px']
            assert len(set(digests))==2 and math.dist(*pos)<=1.05
        rows.append({'trial':path.name,'stop':d['stop'],'region_text_score':round(label,4),'arrived':d['arrived'],'walk_s':round(d['keys']['walk_ms']/1000,3),'max_key_ms':max(k['ms'] for k in ks),'elapsed_s':d['elapsed_s'],'proof':d.get('proof',[])})
    return rows


def figure(root,rows):
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n);canvas=Image.new('RGB',(1260,620),'#eaf0f0');draw=ImageDraw.Draw(canvas)
    draw.text((18,8),'特普洛绿洲 · 后方精致宝箱｜独立传送干跑',font=font(29),fill='#123b43');draw.text((20,57),'每次先排除右侧封印箱，再接近后方目标。两张停车图同时有闭合箱体与“精致的宝箱”提示；没有按 F。',font=font(16),fill='#23434d')
    for i,row in enumerate(rows):
        x=(i%3)*414+15;y=(i//3)*250+100; p=root/row['trial'];im=Image.open(p/row['proof'][-1]) if row['proof'] else Image.new('RGB',(1920,1080));canvas.paste(im.resize((400,225)),(x,y));draw.text((x+4,y+225),f"{row['trial']}   {row['stop']}  W {row['walk_s']:.2f}s",font=font(14),fill='#123b43')
    canvas.save(root/'five-stops.jpg',quality=94)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',type=Path);folder=p.parse_args().batch;rows=audit(folder);(folder/'audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),'utf8');figure(folder,rows);print(json.dumps(rows,ensure_ascii=True))
