"""Recognize the two observed climbing controls, without model inference or input.

Template is a white-pixel mask from a redacted real client screenshot. Matching
both icons rejects ordinary ground skill/burst controls at the same location.
Only the measured 16:9 Chinese desktop layout is supported.
"""
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image


@lru_cache(maxsize=1)
def _template():
    data=json.loads((Path(__file__).resolve().parents[1]/'data/climb-icons.json').read_text(encoding='utf-8'))
    return data['reference_size'],data['boxes'],tuple(frozenset(map(tuple,m)) for m in data['masks'])


def _white(image,box,reference):
    w,h=image.size;rw,rh=reference
    actual=tuple(round(v*n/d) for v,n,d in zip(box,(w,h,w,h),(rw,rh,rw,rh)))
    crop=image.crop(actual).convert('RGB').resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.BICUBIC)
    return {(i%crop.width,i//crop.width) for i,(r,g,b) in enumerate(crop.get_flattened_data())
            if min(r,g,b)>190 and max(r,g,b)-min(r,g,b)<45}


def _match(reference,seen):
    if not reference or not seen:return 0.0
    return max(2*sum((x+dx,y+dy) in seen for x,y in reference)/(len(reference)+len(seen))
               for dx in range(-2,3) for dy in range(-2,3))


def climb_controls(image):
    """Return measured icon scores. Missing/unsupported icons never imply ground."""
    if image.height<620 or abs(image.width/image.height-16/9)>.02:
        return {'climbing':False,'supported':False,'scores':[]}
    size,boxes,refs=_template()
    scores=[round(_match(ref,_white(image,box,size)),4) for ref,box in zip(refs,boxes)]
    return {'climbing':min(scores)>=.90,'supported':True,'scores':scores,
            'source':'paired_climb_control_icons','threshold':.90}
