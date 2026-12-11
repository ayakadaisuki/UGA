"""Lantern Post: a standalone, keyboard-playable first-person delivery quest.
The game never imports the agent. Movement is one grid cell per key press;
wall collision, scene changes and choice correctness are decided here.
"""
from __future__ import annotations
from collections import Counter, deque
import json
import math
from pathlib import Path
import random
from PIL import Image, ImageDraw
from . import lantern_hud as h
from .story_course import font


class Town:
    def __init__(self, seed):
        rng = random.Random(seed)
        self.seed, self.pos, self.yaw = seed, (1,1), rng.randrange(4)
        self.floor, stack = {self.pos}, [self.pos]
        while stack:
            x,y = stack[-1]
            choices = [(dx,dy) for dx,dy in h.DIR if 0 < x+2*dx < h.COLS-1 and
                       0 < y+2*dy < h.ROWS-1 and (x+2*dx,y+2*dy) not in self.floor]
            if not choices:
                stack.pop(); continue
            dx,dy = rng.choice(choices); dest = (x+2*dx,y+2*dy)
            self.floor.update(((x+dx,y+dy), dest)); stack.append(dest)
        # Open loops so different paths are possible. Pick spaced quest sites by
        # reachable walking distance, not by Manhattan distance through walls.
        candidates = [(x,y) for y in range(1,h.ROWS-1) for x in range(1,h.COLS-1)
                      if (x,y) not in self.floor and sum((x+a,y+b) in self.floor for a,b in h.DIR)==2]
        self.floor.update(rng.sample(candidates, min(len(candidates),4)))
        def site(origin, exclude):
            dist, q = {origin:0}, deque([origin])
            while q:
                pt = q.popleft()
                for dx,dy in h.DIR:
                    v = (pt[0]+dx,pt[1]+dy)
                    if v in self.floor and v not in dist: dist[v]=dist[pt]+1; q.append(v)
            pool = sorted((v for v in dist if v not in exclude), key=lambda v:(dist[v], v))
            return rng.choice(pool[-max(2,len(pool)//5):])
        self.sites = []
        for _ in range(3): self.sites.append(site((self.sites or [self.pos])[-1], {self.pos,*self.sites}))
        self.signal, other = rng.sample(list(h.SEALS), 2)
        self.options = [self.signal,other]; rng.shuffle(self.options)
        self.stage, self.phase, self.line = 0,'world',0
        self.events, self.inputs, self.collisions = [], Counter(), 0
        self.lines = (('海雾封住了航道，最后一艘渡船还没进港。',
                       f'把这枚「{h.NAMES[self.signal]}」灯印记住。去找灯塔守望人。'),
                      ('岸灯还没亮。你从引航员那里带来的是哪一枚灯印？',))

    def key(self, k):
        if k not in ('a','d','w','s','f','space','1','2'): return
        self.inputs[k] += 1
        if self.phase == 'world':
            if k in ('a','d'): self.yaw = (self.yaw + (1 if k=='d' else -1))%4
            elif k in ('w','s'):
                dx,dy = h.DIR[self.yaw]; m = 1 if k=='w' else -1
                dest=(self.pos[0]+dx*m,self.pos[1]+dy*m)
                if dest in self.floor: self.pos=dest
                else: self.collisions+=1
            elif k=='f' and self.pos==self.sites[self.stage]:
                self.events.append(('pilot_met','keeper_met','beacon_lit')[self.stage])
                self.phase='ending' if self.stage==2 else 'dialogue'; self.line=0
        elif self.phase=='dialogue' and k=='space':
            if self.line+1<len(self.lines[self.stage]): self.line+=1
            elif self.stage==0:
                self.events.append('seal_received'); self.stage=1; self.phase='world'
            else: self.phase='choice'
        elif self.phase=='choice' and k in ('1','2'): self.choose(int(k)-1)

    def choose(self, i):
        if self.phase!='choice' or i not in (0,1): return
        if self.options[i]==self.signal:
            self.events.append('seal_matched'); self.stage=2; self.phase='world'
        else:
            self.events.append('wrong_seal'); self.phase='failed'

    def click(self, x,y):
        if self.phase=='choice':
            for i,(l,t,r,b) in enumerate(h.OPTIONS):
                if l<=x<=r and t<=y<=b:
                    self.inputs['left_click']+=1; self.choose(i); break

    def witness(self):
        return dict(seed=self.seed, phase=self.phase, events=self.events, inputs=dict(self.inputs),
                    collisions=self.collisions, signal=self.signal, option_rows=self.options,
                    source='independent_game_event_handlers', success=self.phase=='ending')

    def scenery(self):
        im=Image.new('RGB',h.SIZE); d=ImageDraw.Draw(im)
        horizon=232
        for y in range(0,540,3):
            if y<horizon:
                t=y/horizon; c=(int(28+103*t),int(54+99*t),int(81+78*t))
            else:
                t=(y-horizon)/308; c=(int(57+54*t),int(70+45*t),int(73+34*t))
            d.rectangle((0,y,959,y+2),fill=c)
        # Raycast solid masonry; use perpendicular distance for correct perspective.
        ox,oy=self.pos[0]+.5,self.pos[1]+.5; fx,fy=h.DIR[self.yaw]; rx,ry=-fy,fx
        for col in range(0,960,4):
            u=(col/480-1)*.84; vx,vy=fx+u*rx,fy+u*ry
            dx,dy=1/max(abs(vx),1e-8),1/max(abs(vy),1e-8)
            sx,sy=(1 if vx>0 else -1),(1 if vy>0 else -1)
            tx,ty=.5*dx,.5*dy; x,y=self.pos
            for _ in range(32):
                if tx<ty: dist=tx; tx+=dx; x+=sx; vertical=True
                else: dist=ty; ty+=dy; y+=sy; vertical=False
                if (x,y) not in self.floor: break
            top=horizon-int(142/dist); bottom=horizon+int(165/dist)
            tex=((oy+vy*dist) if vertical else (ox+vx*dist))%1
            base=(116,150,149) if vertical else (141,156,145)
            if (x+2*y)%4==0: base=(159,132,109)
            fade=.52+.48/(1+dist*.13)
            if tex<.055 or tex>.96: fade*=.72
            color=tuple(round(c*fade) for c in base)
            d.rectangle((col,top,col+3,bottom), fill=color)
            cap=max(2,int(12/dist)); d.rectangle((col,top,col+3,top+cap), fill=(74,94,96))
            for frac in (.35,.67,.94):
                yy=round(top+(bottom-top)*frac); d.line((col,yy,col+3,yy),fill=tuple(int(c*.80) for c in color))
            if (x*3+y)%5==0 and .34<tex<.61:
                y1=int(top+(bottom-top)*.36); y2=int(top+(bottom-top)*.58)
                d.rectangle((col,y1,col+3,y2),fill=(209,163,101) if .39<tex<.56 else (70,85,85))
        # Billboard only when the target is visible in this corridor, or beside us.
        gx,gy=self.sites[self.stage]; ax,ay=gx-self.pos[0],gy-self.pos[1]
        z=ax*fx+ay*fy; side=ax*rx+ay*ry
        visible=z>=1 and side==0 and all((self.pos[0]+fx*i,self.pos[1]+fy*i) in self.floor for i in range(1,z+1))
        if visible or self.pos==(gx,gy):
            size=int(96/max(1,z)); cx=480; foot=horizon+int(142/max(1,z)); s=max(4,size)
            cloth=((58,101,119),(97,81,120),(186,140,65))[self.stage]
            d.polygon([(cx,foot-s*2),(cx+s//3,foot),(cx-s//3,foot)],fill=cloth,outline=h.INK)
            d.ellipse((cx-s//5,foot-2*s,cx+s//5,foot-2*s+s//2),fill=(215,181,148),outline=h.INK)
            y=foot-2*s-15; d.polygon([(cx,y-8),(cx+7,y),(cx,y+8),(cx-7,y)],fill=h.GOLD)
        return im

    def frame(self):
        im=self.scenery(); d=ImageDraw.Draw(im)
        def text(x,y,value,size=18,color=(231,232,220)):
            d.text((x,y), value, font=font(size),fill=color)
        d.rounded_rectangle((11,8,181,165),8, fill=h.INK)
        text(20,16,'N ↑    港 区 导 航',15)
        for y in range(h.ROWS):
            for x in range(h.COLS):
                cx,cy=h.center((x,y)); color=h.FLOOR if (x,y) in self.floor else h.WALL
                d.rectangle((cx-5,cy-5,cx+4,cy+4), fill=color)
        x,y=h.center(self.sites[self.stage]); d.polygon([(x,y-4),(x+4,y),(x,y+4),(x-4,y)],fill=h.GOLD)
        x,y=h.center(self.pos); dx,dy=h.DIR[self.yaw]; rx,ry=-dy,dx
        d.polygon([(x+4*dx,y+4*dy),(x-2*dx+3*rx,y-2*dy+3*ry),
                   (x-2*dx-3*rx,y-2*dy-3*ry)],fill=h.AVATAR)
        d.rounded_rectangle((654,15,944,80),10, fill=h.INK)
        text(674,20, f'LANTERN POST     /     0{self.stage+1}',14,h.GOLD)
        target=('在旧港找到引航员','将灯印带给守望人','前往灯台，点亮引航灯')[self.stage]
        text(674,43,target,19)
        d.rectangle((0,508,960,540),fill=h.INK)
        text(19,514,'雾港来信   /   W 前进 · A / D 转向 · F 互动 · 空格 对白',14)
        text(785,514,'F8 停止自动运行',14,h.MINT)
        if self.phase=='world' and self.pos==self.sites[self.stage]:
            d.rectangle(h.PROMPT,fill=h.INK);d.line((363,320,596,320),fill=h.MINT,width=3)
            text(412,326,'F   '+('交谈','出示灯印','点亮航灯')[self.stage],17)
        elif self.phase=='dialogue':
            d.rectangle(h.DIALOG,fill=h.INK);d.line((56,367,904,367),fill=h.GOLD,width=3)
            text(82,382,('旧港引航员','灯塔守望人')[self.stage],18,h.GOLD)
            text(82,421,self.lines[self.stage][self.line],21)
            if self.stage==0 and self.line==1: self.badge(d,h.CLUE_AT,self.signal)
            text(776,460,'继续',16,h.MINT);d.line((848,471,872,471),fill=h.MINT,width=3)
        elif self.phase=='choice':
            d.rectangle((107,262,853,465),fill=h.INK); text(126,273,'选择你在旧港见过的灯印',22)
            d.line((126,310,834,310),fill=h.GOLD,width=3)
            for i,(l,t,r,b) in enumerate(h.OPTIONS):
                d.rounded_rectangle((l,t,r,b),5,fill=(45,62,72)); cy=(t+b)//2
                self.badge(d,(172,cy),self.options[i]); text(207,t+12,f'{i+1}   出示「{h.NAMES[self.options[i]]}」灯印',20)
        elif self.phase in ('ending','failed'):
            ok=self.phase=='ending';c=h.MINT if ok else h.ROSE
            d.rectangle((216,154,744,364),fill=h.INK); d.line((216,154,744,154),fill=c,width=3);d.line((216,364,744,364),fill=c,width=3)
            text(252,187,'LANTERN POST  /  EPILOGUE',15,c)
            text(249,226,'雾散，归航' if ok else '灯印不符',39)
            text(252,301,'港灯重新亮起。最后一艘渡船顺利靠岸。' if ok else '守望人没有收到引航员托付的灯印。',20)
        return im

    @staticmethod
    def badge(d,p,name):
        x,y=p;d.polygon([(x,y-17),(x+17,y),(x,y+17),(x-17,y)],fill=h.SEALS[name],outline=(235,226,207),width=2)

