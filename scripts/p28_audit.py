"""Offline acceptance audit. Derive counts from saved actions/proof, not narrative."""
import json
from pathlib import Path
import argparse
import math


def audit(folder):
    report=json.loads((folder/'report.json').read_text('utf8')); results=[]
    for trial in report['trials']:
        num=trial['trial']; trace=folder/f'trace-{num}.jsonl'
        entries=[json.loads(line) for line in trace.read_text('utf8').splitlines()] if trace.exists() else []
        obs=[r for r in entries if r.get('op')=='observe']; last=obs[-1] if obs else {}; previous=obs[-2] if len(obs)>1 else {}
        proofs=trial.get('proof_frames',[]); windows=(trial.get('keys') or {}).get('windows',[])
        both=(len(proofs)==2 and len(set(proofs))==2 and all((folder/p).is_file() for p in proofs) and
              all(r.get('lamp',{}).get('visible') is True and r['lamp_px']<=report['stop_px'] and r['held']==[] for r in (previous,last)))
        if both:
            both=(math.dist(last['fix']['offset'],previous['fix']['offset'])<=1.03 and
                  (folder/proofs[0]).read_bytes() != (folder/proofs[1]).read_bytes())
        if trial.get('arrived') and not both: raise ValueError(f'trial {num}: missing independent stopped evidence')
        if any(w['key'] not in 'WASD' or len(w['key'])!=1 or w['up'] is None for w in windows):
            raise ValueError(f'trial {num}: unapproved or unreleased key')
        if any(r.get('held_after') for r in entries): raise ValueError(f'trial {num}: carry')
        result={'trial':num,'stop':trial['stop'],'reset_verified':bool(trial.get('reset',{}).get('ok')),
                'min_lamp_px':trial.get('best_lamp_px'),'stop_px':last.get('lamp_px'),'two_stopped_proofs':both,
                'key_intervals':len(windows),'max_key_ms':max((w['ms'] for w in windows),default=0),
                'move_s':round(trial.get('movement_ms',0)/1000,2),'W_s':round(trial.get('walk_ms',0)/1000,2),
                'fix_misses':trial.get('fix_misses'),'held_after':trial.get('held_after'),
                'visual':last.get('lamp'),'trial_s':trial.get('elapsed_s')}
        results.append(result)
    return {'source':str(folder),'trials':results,'arrived_proved':sum(bool(r['two_stopped_proofs']) for r in results),
            'within_radius':sum(r['min_lamp_px'] is not None and r['min_lamp_px']<=report['stop_px'] for r in results)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);f=p.parse_args().folder
    data=audit(f);(f/'audit.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8');print(json.dumps(data,ensure_ascii=True))
