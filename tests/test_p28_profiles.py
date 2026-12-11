"""Replay the actual recorded feedback. Does not open any window or send keys."""
from pathlib import Path
import json
from unittest import TestCase, skipUnless
from uga.minimap import Track
from uga.p28_response import ResponseFollower

ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'artifacts/p28-navigation/acceptance/lamp-urnu3o0a'
B=ROOT/'artifacts/p28-navigation/held-out/lamp-f5h7wfgz'

@skipUnless((A/'report.json').exists() and (B/'report.json').exists(),'local acceptance evidence required')
class FrozenProfileTests(TestCase):
    def test_each_profile_reproduces_the_live_control_actions(self):
        track=Track.load(ROOT/'data/routes/snezhnaya-shrine-04.track.json')
        for root,profile in [(A,'standard'),(B,'tight')]:
            for trace in root.glob('trace-*.jsonl'):
                follower=ResponseFollower(track,profile=profile)
                for line in trace.read_text('utf8').splitlines():
                    row=json.loads(line)
                    if row['op']!='decision': continue
                    actual=follower.step(row['position'],None)
                    with self.subTest(trace=trace.name,profile=profile,t_s=row['t_s']):
                        self.assertEqual([actual.get(k) for k in ('kind','keys','dx','walk_ms','reason')],
                                         [row.get(k) for k in ('kind','keys','dx','walk_ms','reason')])
