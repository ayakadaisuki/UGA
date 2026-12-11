"""CLI entry: preview movement by default; live Windows input is opt-in."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep

from .actions import Controls, action_ids, candidate_actions
from .movement import DEFAULT_HOLD_MS, MAX_HOLD_MS, MIN_HOLD_MS
from .movement import Direction, KeyLayout, Move, MovementController, MoveStatus, preview
from .windows import WindowRef, WindowsDesktop, WindowsKeyboard


def _window_ref(text: str) -> WindowRef:
    try:
        return WindowRef.parse(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m uga", description="Universal Game Agent movement prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("windows", help="list visible titled Windows windows (read-only)")
    commands.add_parser('bgi', help='run the project BetterGI bridge; see bgi --help')
    gui = commands.add_parser('harness', help='open the local visual story control panel')
    gui.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    gui.add_argument('--seed', type=int, default=7)
    desktop = commands.add_parser('lantern', help='play Lantern Post in a newly created local game window (foreground input only)')
    desktop.add_argument('--seed', type=int, default=7)
    desktop.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    desktop.add_argument('--execute', action='store_true', help='send short foreground inputs only to the game spawned by this command')
    course = commands.add_parser('course', help='run the synthetic story course (no game input)')
    course.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    course.add_argument('--seed', type=int, default=7)
    course.add_argument('--max-steps', type=int, default=260)
    from .story_pilot import add_arguments as pilot_arguments
    pilot_arguments(commands.add_parser('pilot', help='steer visually toward a tracked quest, then interact'))
    from .gs_pilot import add_arguments as official_arguments
    official_arguments(commands.add_parser(
        'official', help='official 9B action-block pilot for the Kaeya opening; preview by default'))
    from .abilities import add_arguments as macro_arguments
    macro_arguments(commands.add_parser(
        'macro', help='run a bounded BGI-style step list (clicks, drags, holds); preview by default'))
    from .guide import add_arguments as guide_arguments
    guide_arguments(commands.add_parser(
        'guide', help='inspect a video-derived route document and the execution seam'))
    from .route import add_arguments as route_arguments
    route_arguments(commands.add_parser(
        'route', help='run a route document against the live client; preview by default'))
    from .lamp_run import add_arguments as lamp_arguments
    lamp_arguments(commands.add_parser(
        'lamp', help='statue -> warming brazier acceptance run; localises every cycle, '
                     'sends input only with --execute'))
    from .teleport import add_arguments as tp_arguments
    tp_arguments(commands.add_parser(
        'tp', help='write the single-transfer BetterGI script from the installed waypoint table'))
    from .display import add_arguments as display_arguments
    display_arguments(commands.add_parser(
        'display', help='report the client geometry and DPI scale a tool must click in'))
    from .quest import add_arguments as quest_arguments
    quest_arguments(commands.add_parser('quest', help='guided Kaeya hangout; preview by default'))
    move = commands.add_parser("move", help="preview or send a single movement")
    move.add_argument("direction", choices=list(Direction), type=Direction)
    move.add_argument(
        "--duration-ms", type=int, default=DEFAULT_HOLD_MS,
        help=f"hold time: {MIN_HOLD_MS}-{MAX_HOLD_MS} ms (default {DEFAULT_HOLD_MS})",
    )
    move.add_argument("--layout", choices=list(KeyLayout), type=KeyLayout, default=KeyLayout.WASD)
    move.add_argument("--execute", action="store_true", help="enable real input; requires --target")
    move.add_argument("--target", type=_window_ref, help="PID:0xHWND from the windows command")
    move.add_argument("--delay", type=int, choices=range(11), help="seconds to switch to the target (live default: 3)")

    commands.add_parser("actions", help="list supported high-level gameplay actions")
    from .agent import add_agent_arguments
    from .follow_cli import add_arguments as add_follow_arguments
    add_follow_arguments(commands.add_parser('follow', help='follow a visual guide; preview by default'))
    add_agent_arguments(commands.add_parser('agent', help='run the closed-loop model tool agent; preview by default'))
    models = commands.add_parser('models', help='list models from an OpenAI-compatible endpoint')
    models.add_argument('--base-url', default='http://127.0.0.1:1234/v1')
    models.add_argument('--api-key-env', default='', help='optional environment variable containing a bearer token')
    capture = commands.add_parser("observe", help="save and assess a frame of the specified window")
    step = commands.add_parser("step", help="observe, optionally act once, and observe again")
    for command in (capture, step):
        command.add_argument("--target", type=_window_ref, required=True, help="PID:0xHWND from windows")
        command.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    choice = step.add_mutually_exclusive_group()
    choice.add_argument("--action", choices=action_ids(), help="explicit action to preview or execute")
    choice.add_argument("--model", help="local vision model ID; observes and proposes only")
    step.add_argument("--goal", default="Describe the visible game scene and choose one suitable next action.")
    step.add_argument("--base-url", default="http://127.0.0.1:1234/v1", help="loopback OpenAI-compatible API")
    step.add_argument("--allow-attack-proposal", action="store_true", help="include attack in model choices")
    step.add_argument("--execute", action="store_true", help="send one explicit --action")
    step.add_argument("--delay", type=int, choices=range(11), help="seconds to switch windows (live default: 3)")
    step.add_argument("--layout", choices=list(KeyLayout), type=KeyLayout, default=KeyLayout.WASD)
    step.add_argument("--move-ms", type=int, default=DEFAULT_HOLD_MS)
    step.add_argument("--interact-key", choices=("e", "f"), default="f")
    explore = commands.add_parser("explore", help="run one bounded, explicitly enabled visual exploration")
    explore.add_argument("--target", type=_window_ref, required=True, help="PID:0xHWND from windows")
    explore.add_argument("--model", required=True, help="model ID from the supported HTTPS gateway")
    explore.add_argument("--seconds", type=int, default=300, help="hard input budget, at most 300 seconds")
    explore.add_argument("--delay", type=int, choices=range(31), default=12, help="seconds to switch to the target")
    explore.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    explore.add_argument("--execute", action="store_true", help="authorize cropped game frames and restricted input")
    explore.add_argument("--local", action="store_true", help="use LM Studio on loopback instead of the HTTPS gateway")
    explore.add_argument("--profile", type=Path, help="opt-in UI anchor profile for local visual inspection")
    explore.add_argument("--base-url", default="http://127.0.0.1:1234/v1", help="local OpenAI-compatible loopback URL")
    return parser


def _countdown(keyboard: WindowsKeyboard, target: WindowRef, delay: int) -> bool:
    deadline = monotonic() + delay
    if delay:
        print(f"Switch to {target} within {delay}s. Hold F8 to cancel.", file=sys.stderr, flush=True)
    while (remaining := deadline - monotonic()) > 0:
        if keyboard.stop_requested():
            return False
        sleep(min(remaining, 0.015))
    return True


def _game_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .session import new_run, observe, step

    if args.command == "observe":
        print(json.dumps(observe(args.target, new_run(args.output_dir, "observe"))))
        return 0
    if args.execute and not args.action:
        parser.error("--execute requires an explicit --action; model proposals are preview only")
    if args.execute and args.action == "wait":
        parser.error("--action wait does not require --execute")
    if args.delay is not None and not args.execute:
        parser.error("--delay requires --execute")
    if args.allow_attack_proposal and not args.model:
        parser.error("--allow-attack-proposal requires --model")
    try:
        controls = Controls(args.layout, args.interact_key, args.move_ms)
    except ValueError as exc:
        parser.error(str(exc))
    planner = None
    if args.model:
        from .planner import plan_local

        def planner(png, candidates):
            return plan_local(args.base_url, args.model, args.goal, png, candidates)
    executor = None
    if args.execute and args.action != "wait":
        keyboard = WindowsKeyboard(args.target, WindowsDesktop())
        if not _countdown(keyboard, args.target, 3 if args.delay is None else args.delay):
            print(json.dumps({"status": MoveStatus.CANCELLED}))
            return 130
        executor = MovementController(keyboard, args.layout)
    report = step(args.target, new_run(args.output_dir, "step"), controls, action_id=args.action,
                  executor=executor, planner=planner, include_attack=args.allow_attack_proposal)
    print(json.dumps(report))
    if report.get("blocked") or report.get("error"):
        return 1
    execution = report.get("execution")
    if execution is None:
        return 0
    status = execution["status"]
    if status == MoveStatus.CANCELLED:
        return 130
    return 0 if status in (MoveStatus.PREVIEW, MoveStatus.SENT, MoveStatus.WAITED) else 1


def _explore_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.execute:
        parser.error("explore requires --execute to send privacy-cropped frames and bounded game input")
    if not 1 <= args.seconds <= 300:
        parser.error("--seconds must be in [1, 300]")
    from .explore import explore
    from .session import new_run

    if args.profile and not args.local:
        parser.error("UI inspection profiles are only accepted in local mode")
    profile = None
    if args.local:
        from .inspection import UiProfile
        from .planner import _port, plan_local

        _port(args.base_url)
        profile = UiProfile(args.profile) if args.profile else None
    else:
        from .remote import _key, plan_remote

        _key()  # Check presence without printing the credential.
    controls = Controls(move_ms=165)
    keyboard = WindowsKeyboard(args.target, WindowsDesktop())
    executor = MovementController(keyboard, controls.layout)
    if not _countdown(keyboard, args.target, args.delay):
        print(json.dumps({"stop_reason": "f8", "inputs_sent": 0}))
        return 130
    run = new_run(args.output_dir, "explore")
    print(json.dumps({"run": str(run), "model": args.model, "seconds": args.seconds}), flush=True)

    recent = []
    tried = set()

    def planner(png, candidates, timeout_s):
        if args.local:
            goal = ("实时浏览游戏。先在可移动场景试一次左右转视角，再打开主菜单，查看活动、角色和天赋。"
                    "优先探索未看过的内容，看过后返回；不要连续停在同一个已看页面。"
                    "禁止文字输入、购买、领取、配置或战斗；不拍脑袋猜按钮。"
                    "只选一项并直接输出 JSON；场景与理由各不超过20字。"
                    f"最近提议={recent[-6:]}；已提议过的功能={sorted(tried)}。")
            result = plan_local(args.base_url, args.model, goal, png, candidates,
                                timeout_s=timeout_s, use_json_schema=True)
            recent.append(result["action_id"])
            if result["action_id"].startswith(("click_", "look_")):
                tried.add(result["action_id"])
            return result
        goal = ("在可见的游戏场景内进行短步自由探索。只选一个能安全执行的候选动作。"
                "避免走向墙、边缘、敌人、NPC 或交互面板，不确定或看见菜单时等待。"
                "描述附近可见地形和选择理由；不要猜测小地图或已遮挡的信息。")
        return plan_remote(args.model, goal, png, candidates, timeout_s=timeout_s)

    report = explore(args.target, run, controls, executor=executor, planner=planner, seconds=args.seconds,
                     ui_profile=profile)
    summary = {key: report.get(key) for key in ("stop_reason", "model_calls", "inputs_sent", "elapsed_s")}
    print(json.dumps({**summary, "report": str(run / "report.json")}), flush=True)
    if report.get("stop_reason") == "f8":
        return 130
    return 0 if report.get("stop_reason") == "deadline" else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='bgi':
        from .bgi_bridge import main as bgi_main
        return bgi_main(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'harness':
            from .harness import launch
            return launch(args.output_dir, args.seed)
        if args.command == 'lantern':
            if not args.execute: parser.error('lantern requires --execute (input to the newly created local game only)')
            from .lantern_runner import run
            r = run(args.output_dir, args.seed)
            print(json.dumps(r, ensure_ascii=True))
            return 0 if r['success'] else 1
        if args.command == 'course':
            from .story_course import course_command
            return course_command(args, parser)
        if args.command == 'pilot':
            from .story_pilot import command
            return command(args, parser)
        if args.command == 'official':
            from .gs_pilot import command
            return command(args, parser)
        if args.command == 'macro':
            from .abilities import command
            return command(args, parser)
        if args.command == 'follow':
            from .follow import command
            return command(args, parser)
        if args.command == 'guide':
            from .guide import command
            return command(args, parser)
        if args.command == 'route':
            from .route import command
            return command(args, parser)
        if args.command == 'lamp':
            from .lamp_run import command
            return command(args, parser)
        if args.command == 'tp':
            from .teleport import command
            return command(args, parser)
        if args.command == 'display':
            from .display import command
            return command(args, parser)
        if args.command == 'quest':
            from .quest import command
            return command(args, parser)
        if args.command == "explore":
            return _explore_command(args, parser)
        if args.command == "agent":
            from .agent import agent_command
            return agent_command(args, parser)
        if args.command == "models":
            from .agent import models_command
            return models_command(args, parser)
        if args.command == "actions":
            print(json.dumps(candidate_actions(include_attack=True)))
            return 0
        if args.command in ("observe", "step"):
            return _game_command(args, parser)
        if args.command == "windows":
            for window in WindowsDesktop().windows():
                # Keep normal titles readable but tolerate legacy Windows pipe encodings.
                title = json.dumps(window.title, ensure_ascii=False)
                try:
                    title.encode(sys.stdout.encoding or "utf-8")
                except UnicodeEncodeError:
                    title = json.dumps(window.title, ensure_ascii=True)
                print(f"{window.ref}\t{title}")
            return 0

        try:
            action = Move(args.direction, args.duration_ms)
        except ValueError as exc:
            parser.error(str(exc))
        if args.execute and args.target is None:
            parser.error("--execute requires --target PID:0xHWND")
        if not args.execute and (args.target is not None or args.delay is not None):
            parser.error("--target and --delay require --execute")
        receipt = preview(action, args.layout)
        if args.execute:
            keyboard = WindowsKeyboard(args.target, WindowsDesktop())
            delay = 3 if args.delay is None else args.delay
            if not _countdown(keyboard, args.target, delay):
                print(json.dumps({**asdict(receipt), "status": MoveStatus.CANCELLED}))
                return 130
            receipt = MovementController(keyboard, args.layout).execute(action)
        print(json.dumps(asdict(receipt)))
        if receipt.status in (MoveStatus.PREVIEW, MoveStatus.SENT):
            return 0
        return 130 if receipt.status == MoveStatus.CANCELLED else 1
    except KeyboardInterrupt:
        print("uga: interrupted", file=sys.stderr)
        return 130
    except (OSError, RuntimeError) as exc:
        print(f"uga: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
