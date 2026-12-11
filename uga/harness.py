"""Local story panel: owned-window game, offline regression, and Genshin adapter."""
from __future__ import annotations
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import os
from .session import new_run

PHASE = {'world':'寻路','dialogue':'对白','options':'选择回答','album':'完成','failed':'中断'}
ACTION = {'walk':'前进','turn':'转向','interact':'交谈','choose':'选分支','advance':'继续对白','wait':'等待','stop':'停止'}
DESKTOP_PHASE = {'navigate':'寻找可通行路线','dialogue':'阅读对白并记住灯印','interact':'与目标互动',
                 'choice':'根据先前灯印选择回答','ending':'核对结局','unknown':'停止：画面不明','failed':'分支失败'}


def launch(output_dir=Path('artifacts'), seed=7):
    import tkinter as tk
    root = tk.Tk()
    Panel(root, output_dir, seed)
    root.mainloop()
    return 0


class Panel:
    def __init__(self, root, output_dir, seed=7):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.output_dir = root, Path(output_dir)
        root.title('UGA · 本地剧情 Harness')
        self.events = Queue(); self.cancel = Event()
        from .model_service import LocalVisionService
        self.vision_service = LocalVisionService()
        self.running = self.closing = False; self.directory = None
        main=ttk.Frame(root,padding=18);main.pack(fill='both',expand=True)
        ttk.Label(main,text='自动寻路与剧情',font=('Microsoft YaHei UI',17,'bold')).pack(anchor='w')
        ttk.Label(main,text='本机视觉模型 · 观察道路、绕开障碍、交互推进').pack(anchor='w',pady=(2,10))
        self.canvas=tk.Canvas(main,width=480,height=270,bg='#202a31',highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_text(240,135,text='读取任务 → 寻找通路 → 卡住时环视 → 接近并交谈',
                                fill='#dedbcf',font=('Microsoft YaHei UI',10))
        tabs=ttk.Notebook(main);tabs.pack(fill='x',pady=(10,8))
        game=ttk.Frame(tabs,padding=10);practice=ttk.Frame(tabs,padding=10)
        tabs.add(game,text='原神 · 凯亚任务');tabs.add(practice,text='本地练习与回归')
        config=ttk.Frame(game);config.pack(fill='x',pady=(0,6))
        self.nav_mode=tk.StringVar(value='guide')
        ttk.Label(config,text='导航').pack(side='left')
        ttk.Combobox(config,textvariable=self.nav_mode,values=('guide','vision','compass'),state='readonly',width=8).pack(side='left',padx=4)
        self.ending=tk.StringVar(value='kaeya-5')
        ttk.Label(config,text='剧情分支').pack(side='left',padx=(5,0))
        branch=ttk.Combobox(config,textvariable=self.ending,values=tuple(f'kaeya-{n}' for n in range(1,6)),width=9)
        branch.pack(side='left',padx=4)
        def update_mode(*_):
            guided=self.nav_mode.get()=='guide'
            branch.configure(state='disabled' if guided else 'readonly')
            self.live_button.configure(text='按攻略前往凯亚' if guided else '开始自动接近与对白')
        self.seconds=tk.StringVar(value='600')
        ttk.Combobox(config,textvariable=self.seconds,values=('180','300','600','1200','1800'),state='readonly',width=6).pack(side='left',padx=(8,2))
        ttk.Label(config,text='秒').pack(side='left')
        modelrow=ttk.Frame(game);modelrow.pack(fill='x',pady=(0,6))
        self.nav_model=tk.StringVar(value='bonsai-2-27b');self.nav_url=tk.StringVar(value='http://127.0.0.1:6657/v1')
        ttk.Label(modelrow,text='视觉服务').pack(side='left')
        ttk.Entry(modelrow,textvariable=self.nav_url,width=28).pack(side='left',padx=4)
        ttk.Entry(modelrow,textvariable=self.nav_model,width=17).pack(side='left')
        self.live_button=ttk.Button(game,command=self.live)
        self.live_button.pack(anchor='w',pady=(0,5))
        self.nav_mode.trace_add('write',update_mode)
        update_mode()
        self.preview_button=ttk.Button(game,text='只读预览当前任务',command=self.preview)
        self.preview_button.pack(anchor='w',pady=(0,5))
        ttk.Label(game,text='guide：在奥摩斯港开场追踪「与凯亚对话」，默认 V 刷新引导；确认进入对白即停。\nvision：不加载寻路攻略，可继续对白分支。compass：旧策略，需另启 9B 服务。',
                  wraplength=455).pack(anchor='w')
        ttk.Label(practice,text='雾港来信：本项目的独立桌面练习，无需模型服务。',wraplength=455).pack(anchor='w',pady=(0,8))
        row=ttk.Frame(practice);row.pack(fill='x',pady=(0,8))
        ttk.Label(row,text='地图种子').pack(side='left')
        self.seed=tk.StringVar(value=str(seed));ttk.Entry(row,textvariable=self.seed,width=8).pack(side='left',padx=6)
        self.lantern_button=ttk.Button(row,text='启动练习并自动过剧情',command=self.lantern)
        self.lantern_button.pack(side='left')
        self.start_button=ttk.Button(practice,text='离线像素回归（不发键）',command=self.start)
        self.start_button.pack(anchor='w',pady=(0,6))
        ttk.Label(practice,text='练习展示路径规划、对白线索记忆和分支验证，结果单独保存。',wraplength=455).pack(anchor='w')
        controls=ttk.Frame(main);controls.pack(fill='x')
        self.stop_button=ttk.Button(controls,text='停止',command=self.cancel.set,state='disabled');self.stop_button.pack(side='left')
        self.open_button=ttk.Button(controls,text='打开本次结果',command=self.open_result,state='disabled');self.open_button.pack(side='right')
        ttk.Label(main,text='按住 F8、点击停止或切离游戏，即停止本次输入。',wraplength=480).pack(anchor='w',pady=(7,4))
        self.status=tk.StringVar(value='就绪 · 先预览任务，或直接开始。')
        ttk.Label(main,textvariable=self.status,wraplength=480).pack(anchor='w')
        self.image_id=None;self.photo=None
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(50,self.poll)

    def _seed(self):
        try:return int(self.seed.get())
        except ValueError:
            self.status.set('无法开始：种子须为整数。');return None

    def lantern(self):
        if self.running:return
        seed=self._seed()
        if seed is None:return
        def work():
            from .lantern_runner import run
            return 'lantern_done',run(self.output_dir,seed,cancelled=self.cancel.is_set,
                                     on_step=lambda r:self.events.put(('lantern_step',r)),
                                     on_frame=lambda im:self.events.put(('frame',im)))
        self._begin(work,'正在启动独立游戏窗口；F8 或切离游戏可停止。')

    def start(self):
        from .story_course import run_course
        if self.running:return
        seed=self._seed()
        if seed is None:return
        try:directory=new_run(self.output_dir,'harness')
        except OSError as exc:self.status.set(str(exc));return
        def course():
            return 'done',run_course(directory,seed,cancelled=self.cancel.is_set,
                                      on_step=lambda r:self.events.put(('step',r)),
                                      on_frame=lambda im:self.events.put(('frame',im)))
        self._begin(course,f'正在生成离线回归关卡 · 种子 {seed}')

    def _game(self):
        from .windows import WindowsDesktop
        desktop=WindowsDesktop()
        clients=[w for w in desktop.windows() if w.title.strip() in ('原神','Genshin Impact')]
        if len(clients)!=1:raise RuntimeError('未找到唯一的原神游戏窗口（不选择启动器）。')
        return desktop,clients[0].ref

    def preview(self):
        if self.running:return
        def observe_once():
            from .story_pilot import pilot
            _,ref=self._game();directory=new_run(self.output_dir,'pilot-preview')
            report=pilot(ref,directory,execute=False,steps=1,observation_only=True,cancelled=self.cancel.is_set,
                         on_frame=lambda im:self.events.put(('frame',im)))
            return 'preview',report
        self._begin(observe_once,'读取原神客户区并识别任务；不会发送输入。')

    def live(self):
        if self.running:return
        navigation=self.nav_mode.get();model=self.nav_model.get();url=self.nav_url.get();ending=self.ending.get()
        try:seconds=int(self.seconds.get())
        except ValueError:self.status.set('无法开始：运行时长须为整数。');return
        if not 1<=seconds<=1800:self.status.set('无法开始：运行时长须在 1–1800 秒内。');return
        def work():
            import json
            from time import sleep
            from .story_pilot import pilot
            desktop,ref=self._game();directory=new_run(self.output_dir,'pilot-live')
            def stopped():
                report={'run_dir':str(directory.resolve()),'inputs':0,'steps':[],
                        'transitions':[],'confirmed_ending':False,'stop_reason':'cancelled'}
                (directory/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                return 'live',report
            if navigation in ('guide','vision'):
                try:
                    self.vision_service.ensure(self.output_dir,base_url=url,model=model,cancelled=self.cancel.is_set,
                                               status=lambda s:self.events.put(('status',s)))
                except RuntimeError as exc:
                    if str(exc)=='cancelled':return stopped()
                    raise
            if self.cancel.is_set():return stopped()
            if not desktop.is_active(ref):desktop.activate(ref)
            sleep(.3)
            report=pilot(ref,directory,execute=True,steps=180,seconds=seconds,cancelled=self.cancel.is_set,
                         navigation=navigation,nav_model=model,nav_url=url,ending=ending,
                         on_step=lambda r:self.events.put(('pilot_step',r)),
                         on_frame=lambda im:self.events.put(('frame',im)))
            return 'live',report
        self._begin(work,'检查本机视觉服务与游戏窗口；开始后自动观察、绕障、交谈。')

    def _begin(self,run,message):
        self.cancel.clear();self.running=True;self.directory=None
        self.open_button.configure(state='disabled')
        for b in (self.start_button,self.preview_button,self.lantern_button,self.live_button):b.configure(state='disabled')
        self.stop_button.configure(state='normal');self.canvas.delete('all');self.image_id=None;self.status.set(message)
        def worker():
            try:self.events.put(run())
            except Exception as exc:self.events.put(('error',str(exc)))
        Thread(target=worker,name='uga-harness').start()

    def poll(self):
        from PIL import ImageTk
        try:
            while True:
                kind,data=self.events.get_nowait()
                if kind=='frame':
                    self.photo=ImageTk.PhotoImage(data,master=self.root)
                    if self.image_id is None:self.image_id=self.canvas.create_image(0,0,anchor='nw',image=self.photo)
                    else:self.canvas.itemconfigure(self.image_id,image=self.photo)
                elif kind=='step':
                    self.status.set(f"离线第 {data['step']} 步 · {PHASE[data['phase']]} · {ACTION[data['decision']['kind']]}")
                elif kind=='lantern_step':
                    self.status.set(f"桌面第 {data['step']} 步 · {DESKTOP_PHASE.get(data['state'],data['state'])}")
                elif kind=='status':
                    self.status.set(data)
                elif kind=='pilot_step':
                    cmd=data.get('command',{});distance=data.get('distance_m')
                    detail=data.get('visual_decision') or {}
                    self.status.set(f"实机第 {data['index']} 帧 · {data['scene']} · {distance} 米 · "
                                    f"{detail.get('reason') or cmd.get('why','等待核对')}")
                else:
                    self.running=False
                    for b in (self.start_button,self.preview_button,self.lantern_button,self.live_button):b.configure(state='normal')
                    self.stop_button.configure(state='disabled')
                    if kind in ('done','lantern_done'):
                        self.directory=Path(data['report_path']).parent;self.open_button.configure(state='normal')
                        result='已完成本地剧情' if data['success'] else '未完成'
                        mode='桌面游戏' if kind=='lantern_done' else '离线回归'
                        self.status.set(f"{mode}：{result} · {data.get('steps',data.get('step_count'))} 步 · {data['stop_reason']}")
                    elif kind in ('preview','live'):
                        self.directory=Path(data['run_dir']);self.open_button.configure(state='normal')
                        row=data.get('last_observation') or next(iter(reversed(data['steps'])),{})
                        label=f" · {row['distance_m']} 米" if row.get('distance_m') is not None else ''
                        arrival=' · 已确认进入凯亚对白' if data.get('verified_npc_dialogue') else ''
                        ending=' · 已核对结局' if data['confirmed_ending'] else ''
                        self.status.set(f"{'只读' if kind=='preview' else '实机'} · {row.get('text') or row.get('scene','未知')}{label} · "
                                        f"{data['stop_reason']} · 输入 {data['inputs']} 次 · 转场 {len(data['transitions'])} 次{arrival}{ending}")
                    else:self.status.set(f'运行失败：{data}')
        except Empty:pass
        if self.closing and not self.running:
            self.vision_service.close();self.root.destroy()
        else:self.root.after(50,self.poll)

    def open_result(self):
        if self.directory is not None:
            try:os.startfile(self.directory)
            except OSError as exc:self.status.set(f'无法打开结果目录：{exc}')

    def close(self):
        if self.running:
            self.closing=True;self.cancel.set();self.status.set('正在停止并写入本次报告…')
        else:
            self.vision_service.close();self.root.destroy()
