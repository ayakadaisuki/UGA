"""Compare processing the very same archived RGB frame without live input or OCR."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uga import mcp_server
from uga.live_director import LiveDirector
from uga.live_mcp import image_block
from uga.quest_navigation import QuestDirectionTracker


def measure(frame, count):
    results = {}
    def sample(name, fn):
        elapsed, sizes = [], []
        for index in range(count+1):
            start = perf_counter()
            payload = fn()
            size = len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
            if index:
                elapsed.append((perf_counter()-start)*1000)
                sizes.append(size)
        results[name] = dict(median_ms=round(median(elapsed), 3), json_bytes=median(sizes))

    sample('image_v8', lambda: mcp_server._image_block(frame))
    sample('image_preview', lambda: image_block(frame))
    with tempfile.TemporaryDirectory() as tmp, patch.object(mcp_server, 'read_frame', return_value=frame):
        server = mcp_server.MCPServer(local_images=True)
        server._observation_dir = Path(tmp)
        server.controller.target = mcp_server.WindowRef.parse('1:0x1')
        def request(name, **arguments):
            msg = dict(jsonrpc='2.0',id=1,method='tools/call',params=dict(name=name,arguments=arguments))
            result = server.handle(msg)
            if result['result'].get('isError'):
                raise RuntimeError(result['result']['content'][0]['text'])
            return result
        sample('legacy_view', lambda: request('observe_game', include_ocr=False))
        native = SimpleNamespace(capture=frame.copy, profile='world', held_inputs={}, close=lambda: None)
        server.live.session = LiveDirector(native, tmp, QuestDirectionTracker)
        try:
            for mode in ('preview','path','none'):
                sample(mode, lambda: request('uga_live', op='view', image=mode))
        finally:
            server.live.close()
    return dict(source='archived RGB, no actual capture, OCR, IPC, or model', size=frame.size,
                count=count, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--count', type=int, default=15)
    args = parser.parse_args()
    with Image.open(args.image) as frame:
        print(json.dumps(measure(frame.convert('RGB'), args.count), indent=2))
