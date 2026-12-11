"""Plot a completed frozen P28 acceptance batch (no input/capture)."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from uga.minimap import Track, PROJECT_ROOT


def draw(folder):
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    trials=report['trials']; path=Track.load(PROJECT_ROOT/'data/routes/snezhnaya-shrine-04.track.json').reference['approach_path']
    colors=['#177e86','#cf601d','#7661aa','#4973af','#b54860']; bg='#eef3f3'; ink='#19323f'
    canvas=Image.new('RGB',(1340,780),bg); d=ImageDraw.Draw(canvas)
    def text(x,y,s,pt,fill=ink,bold=False):
        fontpath=Path('C:/Windows/Fonts')/('msyhbd.ttc' if bold else 'msyh.ttc')
        font=ImageFont.truetype(str(fontpath),pt) if fontpath.exists() else ImageFont.load_default()
        d.text((x,y),s,font=font,fill=fill,anchor='lt')
    v=report['summary']['verdicts']; text(32,20,'P28 实机验收：从七天神像走到取暖灯并停下',32,bold=True)
    text(32,70,f"同一起点复位 {len(trials)} 次   ·   到达 {v['arrived']}   /   未通过 {v['not_arrived']}   /   未知 {v['unknown']}     |     位置 + 主画面灯体双证据",20)
    d.rounded_rectangle((23,115,440,722),radius=12,fill='#ffffff'); text(43,134,'小地图上的实机轨迹',23,bold=True)
    def xy(p): return (int(365+8.5*p[0]),int(230+8.5*p[1]))
    for x in range(60,420,42): d.line((x,194,x,594),fill='#e9eeee')
    for y in range(194,595,42): d.line((44,y,422,y),fill='#e9eeee')
    d.line([xy(p) for p in path],fill='#bec7c6',width=12)
    for idx,t in enumerate(trials):
        num=t['trial']; color=colors[idx%len(colors)]; tr=folder/f'trace-{num}.jsonl'; series=[]
        if tr.is_file():
            series=[r['fix']['offset'] for r in map(json.loads,tr.read_text('utf8').splitlines()) if r['op']=='observe']
        if len(series)>1:
            d.line([xy(p) for p in series],fill=color,width=2); x,y=xy(series[-1]);d.ellipse((x-4,y-4,x+4,y+4),fill=color)
        col=idx%3; row=idx//3; ox=456+col*291; oy=115+row*297
        d.rounded_rectangle((ox,oy,ox+279,oy+283),radius=10,fill='white'); text(ox+10,oy+12,f'#{num}  '+('已到' if t.get('arrived') else t['stop']),17,color,True)
        photo=folder/f'stop-{num}.png'
        if photo.is_file():
            with Image.open(photo) as raw:
                im=raw.convert('RGB'); rect=(t.get('visual') or {}).get('bbox')
                if rect: ImageDraw.Draw(im).rectangle(rect,outline=(84,255,117),width=8)
                im=im.resize((269,151),Image.Resampling.LANCZOS); canvas.paste(im,(ox+5,oy+42))
        text(ox+10,oy+208, f"最小灯距：{t.get('best_lamp_px','—')} px",16)
        text(ox+10,oy+238, f"移动键实按：{(t.get('movement_ms') or 0)/1000:.1f} 秒",16)
    text(325,192,'神像',17,bold=True); text(58,530,'灯旁',17,bold=True)
    text(43,616,'灰带：攻略折线；彩线：每次实机定位。',16)
    text(43,654,'单位为参考像素，不是米，也不含楼层。',15)
    text(32,743,'截图来自各轮停车画面；有绿框表示通过灯体识别。动作之间松键，没有向龛门发 F。',17)
    output=folder/'acceptance.png'; canvas.save(output); return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);print(draw(p.parse_args().folder))
