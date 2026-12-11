"""Owner-safe local Basalt service controls for the fixed Qwen4 profile.

This module never changes the system environment or the UGA tray.  Its default
paths and profile are pinned to this checkout; tests can inject process and HTTP
adapters without contacting Basalt or starting a process.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = Path(r"D:/AI/Basalt/basalt-v0.7.3-windows-x64/bin/basalt.exe")
CONFIG_REL = Path("configs/basalt-qwen4-local.json")
MODEL = "Qwen4-35B-A3B-Parasyte"
HOST = "127.0.0.1"
PORT = 8090
LUMINE_HOST = "127.0.0.1"
LUMINE_PORT = 18101
SCHEMA = "uga.basalt-owner/v1"
MAX_JSON = 1024 * 1024


class BasaltServiceError(RuntimeError):
    """A safe, user-readable Basalt management failure."""


def _http(method: str, port: int, path: str, timeout: float = 1.5, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON:
            raise BasaltServiceError("服务返回超大 JSON")
        try:
            body = json.loads(raw) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        return response.status, body
    finally:
        conn.close()


def _short_path(path: Path) -> str:
    """Return and verify a real Windows 8.3 path; fail closed elsewhere."""
    if os.name != "nt":
        raise BasaltServiceError("当前系统无法验证 Windows 8.3 短路径，拒绝启动动态视觉服务")
    source = str(path.resolve())
    get_short = ctypes.windll.kernel32.GetShortPathNameW
    get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    get_short.restype = ctypes.c_uint
    needed = get_short(source, None, 0)
    if not needed:
        raise BasaltServiceError("无法获取运行目录的 Windows 短路径，拒绝启动动态视觉服务")
    buffer = ctypes.create_unicode_buffer(needed + 1)
    written = get_short(source, buffer, len(buffer))
    short = buffer.value if written else ""
    if (not short or " " in short or not Path(short).is_dir()
            or not os.path.samefile(source, short)):
        raise BasaltServiceError("运行目录没有可验证的无空格短路径，拒绝启动动态视觉服务")
    return short


def _proc_api():
    try:
        import psutil
    except ImportError as exc:
        raise BasaltServiceError("Basalt 进程管理需要 psutil") from exc
    return psutil


class BasaltService:
    def __init__(self, workspace: str | Path | None = None, *, exe: str | Path = DEFAULT_EXE,
                 process_api=None, http_request: Callable = _http,
                 short_path: Callable[[Path], str] = _short_path,
                 clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep):
        self.root = Path(workspace or ROOT).resolve()
        self.exe = Path(exe)
        self.config = self.root / CONFIG_REL
        self.runtime = self.root / "artifacts/qwen4-runtime"
        self.owner_file = self.runtime / "owner.json"
        self.process_api = process_api
        self.http = http_request
        self.short_path = short_path
        self.clock = clock
        self.sleep = sleeper
        self.child = None
        self.log = None

    def _ps(self):
        return self.process_api if self.process_api is not None else _proc_api()

    def _profile(self):
        try:
            data = json.loads(self.config.read_text(encoding="utf-8"))
            models = data["models"]
            server = data["server"]
            valid = (data.get("version") == 2 and len(models) == 1
                     and models[0].get("alias") == MODEL
                     and server == {"host": HOST, "port": PORT})
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            raise BasaltServiceError(f"项目配置不是固定的本机 Qwen4 profile：{self.config}")
        return data

    def _owner(self):
        try:
            value = json.loads(self.owner_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise BasaltServiceError("owner.json 无法读取；拒绝管理未知进程")
        required = {"schema": str, "pid": int, "create_time": (int, float),
                    "exe": str, "config": str, "port": int, "model": str}
        if type(value) is not dict or any(
                (type(value.get(key)) not in (typ if isinstance(typ, tuple) else (typ,))
                 for key, typ in required.items())):
            raise BasaltServiceError("owner.json 格式无效；拒绝管理未知进程")
        if value["schema"] != SCHEMA:
            raise BasaltServiceError("owner.json schema 无效；拒绝管理未知进程")
        if (value["port"] != PORT or value["model"] != MODEL
                or Path(value["config"]).resolve() != self.config.resolve()
                or Path(value["exe"]).resolve() != self.exe.resolve()):
            raise BasaltServiceError("owner.json 指向其他配置或模型；拒绝管理未知进程")
        return value

    def _listeners(self, port=PORT):
        ps = self._ps()
        found = []
        try:
            connections = ps.net_connections(kind="inet")
        except (AttributeError, OSError, ps.AccessDenied):
            raise BasaltServiceError("无法检查本机监听端口所有者")
        listen_state = getattr(ps, "CONN_LISTEN", "LISTEN")
        for conn in connections:
            if getattr(conn, "type", socket.SOCK_STREAM) != socket.SOCK_STREAM:
                continue
            addr = conn.laddr
            if addr:
                ip = getattr(addr, "ip", None)
                pnum = getattr(addr, "port", None)
                if ip is None or pnum is None:
                    try: ip, pnum = addr[0], addr[1]
                    except (TypeError, IndexError): ip, pnum = "", -1
            else:
                ip, pnum = "", -1
            if getattr(conn, "type", socket.SOCK_STREAM) != socket.SOCK_STREAM:
                continue
            if pnum != port or conn.status != listen_state:
                continue
            if ip != HOST:
                raise BasaltServiceError(f"{port} 监听绑定 {ip!r}，只允许 {HOST}；拒绝管理")
            if type(conn.pid) is not int or conn.pid <= 0:
                raise BasaltServiceError(f"{port} 的 LISTEN PID 未知；拒绝管理")
            found.append(conn.pid)
        return sorted(set(found))

    def _active_connections(self, port=PORT):
        """Report non-listening TCP connections separately from port ownership."""
        ps = self._ps()
        try: connections = ps.net_connections(kind="inet")
        except (AttributeError, OSError, ps.AccessDenied):
            raise BasaltServiceError("无法检查本机活跃连接")
        active = set()
        listen_state = getattr(ps, "CONN_LISTEN", "LISTEN")
        for conn in connections:
            if conn.status == listen_state or str(conn.status).upper() == "TIME_WAIT":
                continue
            for addr in (conn.laddr, conn.raddr):
                if addr and getattr(addr, "port", addr[1] if isinstance(addr, tuple) else None) == port:
                    if type(conn.pid) is int and conn.pid > 0: active.add(conn.pid)
        return sorted(active)

    def _tree(self, pid: int):
        ps = self._ps()
        try:
            root = ps.Process(pid)
            return root, [root, *root.children(recursive=True)]
        except (ps.NoSuchProcess, ps.AccessDenied):
            return None, []

    def _load_health(self):
        try:
            code, body = self.http("GET", PORT, "/health")
        except (OSError, BasaltServiceError):
            return None
        if code != 200 or type(body) is not dict:
            return None
        return body

    def _identity(self):
        try:
            code, body = self.http("GET", PORT, "/v1/models")
        except (OSError, BasaltServiceError):
            return {"http": "unavailable", "configured_model_listed": False, "models": []}
        listed = (code == 200 and type(body) is dict and type(body.get("data")) is list
                  and any(type(row) is dict and row.get("id") == MODEL for row in body["data"]))
        names = [r.get("id") for r in body.get("data", []) if type(r) is dict and type(r.get("id")) is str] if code == 200 and type(body) is dict and type(body.get("data")) is list else []
        return {"http": code, "configured_model_listed": listed, "models": names}

    def _owned(self, owner):
        if owner is None:
            return None, []
        ps = self._ps()
        try:
            root = ps.Process(owner["pid"])
            if (abs(root.create_time() - owner["create_time"]) > 0.01
                    or os.path.normcase(str(Path(root.exe()).resolve())) != os.path.normcase(str(self.exe.resolve()))):
                raise BasaltServiceError("owner PID 出生时间或 EXE 不匹配；拒绝停止")
            cmd = root.cmdline()
        except ps.NoSuchProcess:
            return None, []
        except ps.AccessDenied:
            raise BasaltServiceError("无法核实 owner PID；拒绝停止")
        if not self._command_matches(cmd):
            raise BasaltServiceError("owner 进程完整 serve/config 参数不匹配；拒绝停止")
        return root, [root, *root.children(recursive=True)]

    @contextlib.contextmanager
    def _operation_lock(self):
        self.runtime.mkdir(parents=True, exist_ok=True)
        lock_path = self.runtime / "service.lock"
        stream = lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                if stream.tell() == 0: stream.write(b"0"); stream.flush()
                stream.seek(0)
                try: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc: raise BasaltServiceError("另一个 Basalt start/stop 操作正在运行") from exc
            else:
                import fcntl
                try: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc: raise BasaltServiceError("另一个 Basalt start/stop 操作正在运行") from exc
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            except OSError: pass
            stream.close()

    def _command_matches(self, command):
        if not command: return False
        norm = lambda value: os.path.normcase(os.path.normpath(str(value))).casefold()
        expected = norm(self.exe.resolve())
        config = norm(self.config.resolve())
        actual = [str(value) for value in command]
        return (len(actual) == 4 and norm(actual[0]) == expected and actual[1:] == ["serve", "--config", str(self.config.resolve())]) or \
               (len(actual) == 3 and norm(actual[0]) == expected and actual[1] == "serve" and actual[2].casefold() == "--config=" + config)

    def _verified_tree_for_listeners(self, owner, listeners):
        if owner is None:
            return False
        root, tree = self._owned(owner)
        if root is None or not listeners:
            return False
        tree_pids = {proc.pid for proc in tree}
        if not set(listeners).issubset(tree_pids):
            return False
        return True

    def status(self):
        self._profile()
        listeners = self._listeners()
        active = self._active_connections()
        owner = self._owner()
        health = self._load_health() if listeners else None
        identity = self._identity() if listeners else {"http": "unavailable", "configured_model_listed": False, "models": []}
        health_ok = (health is not None and health.get("service") == "basalt"
                     and health.get("status") == "ok" and health.get("model") == MODEL
                     and health.get("images") is True and health.get("loaded") is True
                     and health.get("loading") is False)
        model_ok = identity["http"] == 200 and identity["models"] == [MODEL]
        ownership_ok = self._verified_tree_for_listeners(owner, listeners)
        ready = bool(health_ok and model_ok and ownership_ok)
        state = "ready" if ready else ("loading" if health is not None and health.get("loaded") is False else "unavailable")
        return {"state": state, "health": {"http": 200 if health is not None else "unavailable",
                "service": health.get("service") if health is not None else None,
                "status": health.get("status") if health is not None else None,
                "model": health.get("model") if health is not None else None,
                "images": health.get("images") if health is not None else None,
                "loaded": health.get("loaded") if health is not None else None,
                "loading": health.get("loading") if health is not None else None,
                "ready": health_ok}, "identity": identity, "listener_pids": listeners,
                "active_connection_pids": active, "owner_record": owner is not None,
                "ownership_verified": ownership_ok, "visual_tested": False}

    def _lumine_alive(self):
        try:
            code, _ = self.http("GET", LUMINE_PORT, "/health")
            return 100 <= code < 600
        except OSError:
            return False

    def _write_owner(self, process):
        value = {"schema": SCHEMA, "pid": process.pid, "create_time": process.create_time(),
                 "exe": str(self.exe.resolve()), "config": str(self.config.resolve()),
                 "port": PORT, "model": MODEL}
        self.runtime.mkdir(parents=True, exist_ok=True)
        tmp = self.owner_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
        os.replace(tmp, self.owner_file)

    def start(self, timeout_s: float = 180):
        with self._operation_lock():
            return self._start_locked(timeout_s)

    def _start_locked(self, timeout_s: float):
        if not 1 <= timeout_s <= 900:
            raise ValueError("timeout_s must be between 1 and 900")
        self._profile()
        current = self.status()
        if current["state"] == "ready":
            return {**current, "state": "reused"}
        recorded_owner = self._owner()
        if recorded_owner is not None:
            owner_process, _ = self._owned(recorded_owner)
            if owner_process is not None:
                raise BasaltServiceError("owner.json 的 Basalt 进程仍存活；拒绝覆盖或重复启动")
            if current["listener_pids"]:
                raise BasaltServiceError("owner PID 已退出但端口仍有监听；拒绝清除记录或认领外来服务")
            self.owner_file.unlink(missing_ok=True)
        if current["listener_pids"]:
            raise BasaltServiceError("8090 已有未知或未就绪的监听服务；拒绝替换")
        if self._lumine_alive():
            raise BasaltServiceError("Lumine 18101 仍有响应；拒绝启动 Basalt")
        if not self.exe.is_file():
            raise BasaltServiceError(f"未找到 Basalt 可执行文件：{self.exe}")
        temp = self.runtime / "tmp"
        home = self.runtime / "home"
        temp.mkdir(parents=True, exist_ok=True)
        home.mkdir(parents=True, exist_ok=True)
        short_temp = self.short_path(temp)
        if " " in short_temp or not Path(short_temp).is_dir() or not os.path.samefile(temp, short_temp):
            raise BasaltServiceError("TEMP 短路径校验失败，拒绝启动动态视觉服务")
        env = dict(os.environ)
        env.update(TEMP=short_temp, TMP=short_temp, TMPDIR=short_temp,
                   USERPROFILE=str(home.resolve()), HOME=str(home.resolve()))
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.log = (self.runtime / "basalt-service.log").open("a", encoding="utf-8")
        command = [str(self.exe), "serve", "--config", str(self.config.resolve())]
        try:
            self.child = subprocess.Popen(command, cwd=str(self.exe.parent), env=env,
                stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
                shell=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self.log.close(); self.log = None
            raise BasaltServiceError(f"Basalt 启动失败：{exc}") from exc
        ps = self._ps()
        try:
            root = ps.Process(self.child.pid)
            self._write_owner(root)
        except Exception:
            self._terminate_spawned_only()
            raise
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            if self.child.poll() is not None:
                raise BasaltServiceError(f"Basalt 启动进程退出 {self.child.returncode}；请检查 artifacts/qwen4-runtime/basalt-service.log")
            report = self.status()
            if report["state"] == "ready":
                if not any(pid in {p.pid for p in self._tree(root.pid)[1]} for pid in report["listener_pids"]):
                    raise BasaltServiceError("8090 监听者不属于本次 Basalt 进程树；拒绝认领")
                return {"state": "started", "pid": root.pid, **report}
            self.sleep(0.4)
        raise BasaltServiceError(f"Basalt 启动超时；当前状态：{self.status()}")

    def _terminate_spawned_only(self):
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill(); self.child.wait(timeout=2)
        if self.log:
            self.log.close(); self.log = None

    def stop(self, timeout_s: float = 15):
        with self._operation_lock():
            return self._stop_locked(timeout_s)

    def _stop_locked(self, timeout_s: float):
        self._profile()
        owner = self._owner()
        if owner is None:
            if self._listeners():
                raise BasaltServiceError("8090 有监听但没有有效 owner.json；拒绝停止未知服务")
            return {"state": "stopped", "already_stopped": True}
        root, tree = self._owned(owner)
        if root is None:
            if self._listeners():
                raise BasaltServiceError("owner PID 已退出但 8090 仍有监听；拒绝清理 owner 或认领外来服务")
            self.owner_file.unlink(missing_ok=True)
            return {"state": "stopped", "already_stopped": True}
        tree_pids = {p.pid for p in tree}
        listener_pids = set(self._listeners())
        if not listener_pids or not listener_pids.issubset(tree_pids):
            raise BasaltServiceError("8090 监听者不属于 owner 进程树；拒绝卸载或停止")
        active_pids = self._active_connections()
        if active_pids:
            raise BasaltServiceError(f"Basalt 仍有活动连接 {active_pids}；拒绝卸载")
        # Unload only after proving the local listener belongs to this owner and is idle.
        try:
            code, _ = self.http("POST", PORT, "/unload", body={})
        except OSError as exc:
            raise BasaltServiceError(f"Basalt unload 请求失败：{exc}") from exc
        if code not in (200, 202, 204):
            raise BasaltServiceError(f"Basalt /unload 返回 HTTP {code}；未停止进程")
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            health = self._load_health()
            if health is not None and health.get("loaded") is False:
                break
            self.sleep(0.25)
        else:
            raise BasaltServiceError("/unload 后未确认 health.loaded=false；保留进程")
        # Recheck exact root identity and listener ownership immediately before termination.
        root, tree = self._owned(owner)
        if root is None:
            self.owner_file.unlink(missing_ok=True)
            return {"state": "stopped", "unloaded": True, "process_exited": True}
        tree_pids = {p.pid for p in tree}
        if not set(self._listeners()).issubset(tree_pids):
            raise BasaltServiceError("停止前 listener 所有权发生变化；拒绝终止进程")
        ps = self._ps()
        children = tree[1:]
        for proc in reversed(children):
            try: proc.terminate()
            except (ps.NoSuchProcess, ps.AccessDenied): pass
        try: ps.wait_procs(children, timeout=3)
        except (AttributeError, OSError): pass
        try: root.terminate()
        except (ps.NoSuchProcess, ps.AccessDenied): pass
        try: root.wait(timeout=5)
        except ps.TimeoutExpired:
            root.kill(); root.wait(timeout=2)
        # Wait for all owned descendants and the port to disappear before clearing owner record.
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            still_live = []
            for proc in tree:
                try:
                    alive = proc.is_running() if hasattr(proc, "is_running") else True
                    if alive: still_live.append(proc.pid)
                except ps.NoSuchProcess: pass
            if not still_live and not self._listeners():
                break
            self.sleep(0.25)
        if still_live or self._listeners():
            raise BasaltServiceError("停止后仍有 owner 子进程或 8090 LISTEN；保留 owner 记录")
        self.owner_file.unlink(missing_ok=True)
        if self.log:
            self.log.close(); self.log = None
        self.child = None
        return {"state": "stopped", "unloaded": True, "process_exited": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "start", "stop"))
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    args = parser.parse_args(argv)
    service = BasaltService(args.workspace, exe=args.exe)
    try:
        if args.command == "status": result = service.status()
        elif args.command == "start": result = service.start(args.timeout)
        else: result = service.stop(args.timeout)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (BasaltServiceError, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
