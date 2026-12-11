"""Win32 host for the local game. WM_PRINTCLIENT paints the same cached bitmap
as WM_PAINT; the policy receives a real window capture, never this bitmap.
"""
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path


def play_window(title, seed, witness_path, stop_event):
    from .lantern_game import Town
    from .observation import _BitmapInfo, _BitmapInfoHeader
    u=c.WinDLL('user32',use_last_error=True);g=c.WinDLL('gdi32',use_last_error=True);k=c.WinDLL('kernel32')
    proc_type=c.WINFUNCTYPE(c.c_ssize_t,w.HWND,w.UINT,w.WPARAM,w.LPARAM)
    class WC(c.Structure):
        _fields_=[('style',w.UINT),('proc',proc_type),('cls',c.c_int),('extra',c.c_int),
                  ('instance',w.HINSTANCE),('icon',w.HANDLE),('cursor',w.HANDLE),('brush',w.HANDLE),
                  ('menu',w.LPCWSTR),('name',w.LPCWSTR)]
    class PAINT(c.Structure):
        _fields_=[('dc',w.HDC),('erase',w.BOOL),('rect',w.RECT),('restore',w.BOOL),
                  ('update',w.BOOL),('reserved',c.c_byte*32)]
    for dll,name,args,result in (
        (k,'GetModuleHandleW',[w.LPCWSTR],w.HMODULE),
        (u,'RegisterClassW',[c.POINTER(WC)],w.WORD),
        (u,'CreateWindowExW',[w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,c.c_int,c.c_int,c.c_int,c.c_int,
                            w.HWND,w.HMENU,w.HINSTANCE,c.c_void_p],w.HWND),
        (u,'DefWindowProcW',[w.HWND,w.UINT,w.WPARAM,w.LPARAM],c.c_ssize_t),
        (u,'AdjustWindowRectEx',[c.POINTER(w.RECT),w.DWORD,w.BOOL,w.DWORD],w.BOOL),
        (u,'ShowWindow',[w.HWND,c.c_int],w.BOOL),
        (u,'UpdateWindow',[w.HWND],w.BOOL),
        (u,'BeginPaint',[w.HWND,c.POINTER(PAINT)],w.HDC),
        (u,'EndPaint',[w.HWND,c.POINTER(PAINT)],w.BOOL),
        (u,'InvalidateRect',[w.HWND,c.c_void_p,w.BOOL],w.BOOL),
        (u,'DestroyWindow',[w.HWND],w.BOOL),
        (u,'SetTimer',[w.HWND,c.c_size_t,w.UINT,c.c_void_p],c.c_size_t),
        (u,'KillTimer',[w.HWND,c.c_size_t],w.BOOL),
        (u,'GetMessageW',[c.POINTER(w.MSG),w.HWND,w.UINT,w.UINT],w.BOOL),
        (u,'TranslateMessage',[c.POINTER(w.MSG)],w.BOOL),
        (u,'DispatchMessageW',[c.POINTER(w.MSG)],c.c_ssize_t),
        (u,'LoadCursorW',[w.HINSTANCE,c.c_void_p],w.HANDLE),
        (g,'StretchDIBits',[w.HDC,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,
                            c.c_void_p,c.POINTER(_BitmapInfo),w.UINT,w.DWORD],c.c_int),
    ):
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=result
    try:u.SetProcessDpiAwarenessContext(c.c_void_p(-4))
    except AttributeError:pass
    game=Town(seed); pixels=game.frame().tobytes('raw','BGRX')
    info=_BitmapInfo();info.header=_BitmapInfoHeader(c.sizeof(_BitmapInfoHeader),960,-540,1,32,0,len(pixels),0,0,0,0)
    def persist():
        dest=Path(witness_path);tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(game.witness(),ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(dest)
    def paint(dc):
        g.StretchDIBits(dc,0,0,960,540,0,0,960,540,pixels,c.byref(info),0,0x00CC0020)
    keys={65:'a',68:'d',87:'w',83:'s',70:'f',32:'space',49:'1',50:'2'}
    @proc_type
    def callback(hwnd,msg,wp,lp):
        nonlocal pixels
        if msg==0x0F:
            ps=PAINT();dc=u.BeginPaint(hwnd,c.byref(ps));paint(dc);u.EndPaint(hwnd,c.byref(ps));return 0
        if msg in (0x317,0x318):paint(wp);return 0
        if msg==0x14:return 1
        if msg==0x100:
            if wp in (27,119):u.DestroyWindow(hwnd);return 0
            # Genshin-style scan-code input also works when the user's active
            # keyboard layout is an IME and Windows reports VK_PROCESSKEY.
            physical={0x1e:'a',0x20:'d',0x11:'w',0x1f:'s',0x21:'f',0x39:'space',0x02:'1',0x03:'2'}
            key=physical.get((lp>>16)&0xff,keys.get(wp))
            if key and not (lp & (1<<30)):
                game.key(key);pixels=game.frame().tobytes('raw','BGRX');u.InvalidateRect(hwnd,None,False)
            return 0
        if msg==0x201:
            game.click(lp&65535,(lp>>16)&65535);pixels=game.frame().tobytes('raw','BGRX');u.InvalidateRect(hwnd,None,False);return 0
        if msg==0x113:
            if stop_event.is_set():u.DestroyWindow(hwnd)
            return 0
        if msg==0x10:u.DestroyWindow(hwnd);return 0
        if msg==0x02:
            u.KillTimer(hwnd,1);u.PostQuitMessage(0);return 0
        return u.DefWindowProcW(hwnd,msg,wp,lp)
    instance=k.GetModuleHandleW(None);name='UGA_Lantern_Window'
    wc=WC(3,callback,0,0,instance,None,u.LoadCursorW(None,c.c_void_p(32512)),None,None,name)
    if not u.RegisterClassW(c.byref(wc)):raise c.WinError(c.get_last_error())
    style=0x00CA0000;r=w.RECT(0,0,960,540);u.AdjustWindowRectEx(c.byref(r),style,False,0)
    hwnd=u.CreateWindowExW(0,name,title,style,130,100,r.right-r.left,r.bottom-r.top,None,None,instance,None)
    if not hwnd:raise c.WinError(c.get_last_error())
    u.ShowWindow(hwnd,5);u.UpdateWindow(hwnd);u.SetTimer(hwnd,1,80,None)
    try:
        msg=w.MSG()
        while u.GetMessageW(c.byref(msg),None,0,0)>0:
            u.TranslateMessage(c.byref(msg));u.DispatchMessageW(c.byref(msg))
    finally:persist()
