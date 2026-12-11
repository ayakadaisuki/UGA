"""Build a standalone, privacy-masked HTML review of real quest pilot runs."""
from __future__ import annotations
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from uga.quest_vision import privacy_frame

ROOT=Path(__file__).resolve().parents[1]


def image_data(path):
    if not path.is_file():
        return None
    with Image.open(path) as source:
        image=privacy_frame(source).convert('RGB')
        image.thumbnail((1280,720))
        output=BytesIO();image.save(output,'JPEG',quality=78,optimize=True)
    return 'data:image/jpeg;base64,'+base64.b64encode(output.getvalue()).decode('ascii')


def build(reports, destination, title='凯亚任务 · 实机记录'):
    runs=[]
    for path in reports:
        path=Path(path).resolve();raw=json.loads(path.read_text(encoding='utf-8'))
        directory=path.parent
        frames=[]
        for row in raw.get('steps',[]):
            index=row['index'];name=f'frame-{index:03}.png'
            image=image_data(directory/name)
            if image is None and index==1:image=image_data(directory/'before.png')
            survey=row.get('survey_image')
            frames.append({'index':index,'scene':row.get('scene'),'task':row.get('text'),
                           'distance':row.get('distance_m'),'sent':row.get('sent',False),
                           'action':(row.get('visual_decision') or {}).get('action_id') or (row.get('command') or {}).get('kind'),
                           'reason':(row.get('visual_decision') or {}).get('reason') or (row.get('command') or {}).get('why'),
                           'waiting':row.get('waiting'),'image':image,
                            'model':image_data(directory/row['model_image']) if row.get('model_image') and Path(row['model_image']).name==row['model_image'] else None,
                            'survey':image_data(directory/survey) if survey and Path(survey).name==survey else None})
        last=raw.get('last_observation') or {}
        distances=[r['distance'] for r in frames if r['distance'] is not None]
        try:
            report_ref=path.relative_to(ROOT).as_posix()
        except ValueError:
            report_ref=path.name
        runs.append({'name':directory.name,'report':report_ref,'mode':raw.get('mode'),
                     'inputs':raw.get('inputs',0),'steps':len(frames),'seconds':raw.get('elapsed_s'),
                     'stop':raw.get('stop_reason'),'reached':raw.get('reached_npc',False),
                     'transitions':len(raw.get('transitions',[])),'ending':raw.get('confirmed_ending',False),
                     'start':distances[0] if distances else None,'last':last.get('distance_m'),
                     'minimum':min(distances) if distances else None,'frames':frames,
                     'last_image':image_data(directory/'last-view.png')})
    data=json.dumps({'title':title,'runs':runs},ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    page=HTML.replace('__DATA__',data)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(page,encoding='utf-8')
    print(json.dumps({'html':str(destination.resolve()),'runs':len(runs),'bytes':destination.stat().st_size},ensure_ascii=True))
    return 0


HTML=r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UGA · 实机记录</title>
<style>
:root{color-scheme:dark;font-family:"Microsoft YaHei UI",system-ui,sans-serif;background:#0e141d;color:#e6edf4}*{box-sizing:border-box}
body{margin:0}main{max-width:1440px;margin:auto;padding:32px}header{display:flex;align-items:end;justify-content:space-between;gap:24px;margin-bottom:24px}
h1{font-size:30px;margin:4px 0 12px}p{color:#aab9c9;line-height:1.7;margin:6px 0}.eyebrow{color:#77d3c7;letter-spacing:3px;font-size:12px;font-weight:700}
select,button,input{font:inherit}select,button{background:#1c2a39;color:inherit;border:1px solid #3b5165;border-radius:8px;padding:9px 13px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}button:hover:enabled{background:#294158}select{max-width:280px}
#verdict{border-left:4px solid #e9bb72;padding:13px 18px;background:#1d2530;border-radius:6px;margin-bottom:20px;line-height:1.7}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:20px}.metric{background:#192330;border:1px solid #2b3e51;border-radius:10px;padding:16px}.metric span{display:block;font-size:12px;color:#aab9c9}.metric strong{display:block;font-size:25px;margin-top:9px}
.viewer{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:20px}.visual{min-width:0;background:#080c12;border:1px solid #2b3e51;border-radius:12px;overflow:hidden}.stage{position:relative;display:grid;place-items:center;min-height:360px;aspect-ratio:16/9}img{display:block;width:100%;height:100%;object-fit:contain}#noimage{position:absolute;inset:0;display:grid;place-items:center;color:#aab9c9}nav{display:flex;align-items:center;gap:12px;padding:13px;background:#192330}input{flex:1;min-width:60px;accent-color:#77d3c7}#counter{min-width:74px;font-variant-numeric:tabular-nums;text-align:right}aside{background:#192330;border:1px solid #2b3e51;border-radius:12px;padding:20px}aside h2{font-size:18px;margin:0 0 18px}dl{margin:0}dt{font-size:12px;color:#aab9c9;margin:18px 0 6px}dd{margin:0;line-height:1.7;overflow-wrap:anywhere}.sent{color:#77d3c7}.unsent{color:#e9bb72}#survey{margin-top:20px;width:100%}.foot{font-size:12px;margin-top:22px;overflow-wrap:anywhere}#source{user-select:all}
@media(max-width:900px){main{padding:20px}.viewer{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,1fr)}header{align-items:start;flex-direction:column}.stage{min-height:180px}}
</style>
<main><header><div><div class="eyebrow">UNIVERSAL GAME AGENT / LOCAL REVIEW</div><h1 id="title"></h1><p>逐步核对截图、模型决定与实际输入。图片已遮挡聊天区与 UID。</p></div><label>选择实测 <select id="runs" aria-label="选择实测记录"></select></label></header>
<div id="verdict" role="status"></div><section class="metrics" aria-label="实测统计"><div class="metric"><span>任务距离 · 起点 → 末次</span><strong id="distance"></strong></div><div class="metric"><span>真实输入 / 观察</span><strong id="inputs"></strong></div><div class="metric"><span>观察到对白转场</span><strong id="transitions"></strong></div><div class="metric"><span>确认目标结局</span><strong id="ending"></strong></div><div class="metric"><span>执行用时</span><strong id="seconds"></strong></div></section>
<section class="viewer"><div class="visual"><div class="stage"><span id="noimage">此观察未保存单独截图</span><img id="frame" alt="当前观察画面"></div><nav aria-label="截图回放"><button id="prev">上一步</button><input id="scrub" type="range" min="0" value="0" aria-label="选择观察帧"><button id="next">下一步</button><span id="counter"></span></nav></div>
<aside><h2 id="step"></h2><dl><dt>实际执行</dt><dd id="sent"></dd><dt>场景 / 距离</dt><dd id="scene"></dd><dt>动作</dt><dd id="action"></dd><dt>选择理由</dt><dd id="reason"></dd><dt>任务文字</dt><dd id="task"></dd></dl><button id="modelview" hidden>查看模型实际输入</button><button id="survey" hidden>查看六方向环视</button></aside></section>
<p class="foot">帧图是动作前的观察；“末次画面”用于核对动作后的状态。输入已发送不等于路线或任务成功。主代理的辅助准备与外部 BetterGI 操作不并入本页自主输入数。<br>停止原因：<span id="stop"></span><br>原始报告：<span id="source"></span></p></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.querySelector('#data').textContent),el=id=>document.getElementById(id);let run,index=0,showSurvey=false,showModel=false;
function text(id,value){el(id).textContent=value??'未读到'}
text('title',data.title);data.runs.forEach((r,i)=>{const option=document.createElement('option');option.value=i;option.textContent=r.name;el('runs').append(option)});
function load(){run=data.runs[Number(el('runs').value)];index=0;showSurvey=false;showModel=false;text('verdict',run.ending?'已观察并确认目标结局。':run.reached?`已接近 NPC；观察到 ${run.transitions} 次转场，尚未确认结局。`:'尚未确认到达凯亚；本记录用于检查寻路与脱困，邀约验收尚未通过。');text('distance',`${run.start??'—'} → ${run.last??'—'} m`);text('inputs',`${run.inputs} / ${run.steps}`);text('transitions',run.transitions);text('ending',run.ending?'是':'否');text('seconds',`${run.seconds??'—'} s`);text('stop',run.stop);text('source',run.report);el('scrub').max=run.frames.length;render()}
function render(){const final=index===run.frames.length,row=final?null:run.frames[index];const image=final?run.last_image:showSurvey?row.survey:showModel?row.model:row.image;el('frame').hidden=!image;el('noimage').hidden=!!image;if(image)el('frame').src=image;else el('frame').removeAttribute('src');text('step',final?'末次画面':`第 ${row.index} 次观察`);text('sent',final?'只核对结束状态':row.sent?'已发送':'未发送');el('sent').className=row?.sent?'sent':'unsent';text('scene',final?`末次距离 ${run.last??'—'} m`:`${row.scene} · ${row.distance??'—'} m`);text('action',row?.action??'—');text('reason',final?run.stop:row.reason??row.waiting??'—');text('task',row?.task??'—');text('counter',`${index+1} / ${run.frames.length+1}`);el('scrub').value=index;el('prev').disabled=index===0;el('next').disabled=final;el('survey').hidden=!row?.survey;text('survey',showSurvey?'返回当前画面':'查看六方向环视');el('modelview').hidden=!row?.model;text('modelview',showModel?'返回观察画面':'查看模型实际输入')}
function move(delta){index=Math.max(0,Math.min(run.frames.length,index+delta));showSurvey=showModel=false;render()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);el('scrub').oninput=()=>{index=Number(el('scrub').value);showSurvey=showModel=false;render()};el('runs').onchange=load;el('survey').onclick=()=>{showSurvey=!showSurvey;showModel=false;render()};el('modelview').onclick=()=>{showModel=!showModel;showSurvey=false;render()};document.addEventListener('keydown',event=>{if(event.target.tagName==='SELECT')return;if(event.key==='ArrowLeft'){event.preventDefault();move(-1)}if(event.key==='ArrowRight'){event.preventDefault();move(1)}});if(data.runs.length)load();
</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--title',default='凯亚任务 · 实机记录')
    args=parser.parse_args()
    return build(args.report,args.output,args.title)


if __name__=='__main__':
    raise SystemExit(main())
