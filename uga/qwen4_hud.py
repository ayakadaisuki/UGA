"""A native-pixel Genshin task-text crop. It is auxiliary OCR evidence, never a movement target."""
from PIL import Image

TASK_ROI=(.017,.206,.232,.289)

def task_detail(image):
    w,h=image.size
    if w<480 or h<250:raise ValueError('task text is too small for a useful native crop')
    box=tuple(round(v*n) for v,n in zip(TASK_ROI,(w,h,w,h)))
    cut=image.crop(box).convert('RGB')
    return cut.resize((640,max(32,round(640*cut.height/cut.width))),Image.Resampling.LANCZOS)
