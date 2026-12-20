from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUNDLE = PROJECT_ROOT / "tools" / "dsh-uga-mcp"


def _launcher_args(project: Path) -> list[str]:
    # Restrict the generated config to the standard command + argv fields.
    # `cwd` is not consistently supported across host config dialects.
    bootstrap = (
        "import runpy,sys; "
        f"sys.path.insert(0, {str(project)!r}); "
        "runpy.run_module('uga.mcp_server', run_name='__main__')"
    )
    return ["-B", "-X", "utf8", "-c", bootstrap]


def _yaml_string(value: str) -> str:
    # JSON's quoted string syntax is a valid YAML scalar, including Windows paths.
    return json.dumps(value, ensure_ascii=False)


def qoder_server(project: Path, python: Path) -> dict:
    root = project.resolve()
    return {
        'type': 'stdio',
        'command': str(python.resolve()),
        'args': ['-I', '-B', '-u', '-X', 'utf8', str(root / 'scripts' / 'qoder_uga_mcp.py')],
        'cwd': str(root),
        'protocolVersion': '2025-11-25',
        'timeout': 300000,
    }


def build_outputs(project: Path, python: Path, server_name: str) -> dict[str, bytes]:
    project = project.resolve()
    python = python.resolve()
    if not (project / "uga" / "mcp_server.py").is_file():
        raise ValueError(f"not a UGA project root: {project}")
    if not server_name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in server_name):
        raise ValueError("server name may contain only letters, digits, underscore, and hyphen")

    args = _launcher_args(project)
    client_config = {
        "mcpServers": {
            server_name: {
                "command": str(python),
                "args": args,
            }
        }
    }
    package = {
        "name": "@local/uga-lumine2-mcp",
        "version": "1.0.0",
        "private": True,
        "type": "module",
        "exports": {"./locale/*.json": "./locale/*.json", "./icon": "./icon.svg"},
        "files": ["cordis.patch.yml", "locale/*.json", "docs", "icon.svg"],
        "dsh": {"bundle": {"patch": "./cordis.patch.yml"}},
    }
    patch = "\n".join([
        "- insert:",
        "    - id: uga-lumine2",
        "      name: '@deepseek-ai/dsh-mcp-client'",
        "      config:",
        f"        serverName: {_yaml_string(server_name)}",
        "        transport: stdio",
        f"        command: {_yaml_string(str(python))}",
        "        args:",
        *[f"          - {_yaml_string(arg)}" for arg in args],
        "        startupTimeoutMs: 20000",
        "        closeTimeoutMs: 8000",
        "        toolCallTimeoutMs: 300000",
        "        failOnStartupError: true",
        "        toolLoading: eager",
        "",
    ])
    outputs: dict[str, bytes] = {
        "mcpServers.json": (json.dumps(client_config, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        "qoder-mcp.json": (json.dumps({'mcpServers': {server_name: qoder_server(project, python)}},
                                      ensure_ascii=False, indent=2) + '\n').encode('utf-8'),
        "dsh-uga-mcp/package.json": (json.dumps(package, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        "dsh-uga-mcp/cordis.patch.yml": patch.encode("utf-8"),
    }
    for source in ("locale/en.json", "locale/zh.json", "docs/DETAIL.md", "icon.svg"):
        path = SOURCE_BUNDLE / source
        if not path.is_file():
            raise FileNotFoundError(f"required bundle source is missing: {path}")
        outputs[f"dsh-uga-mcp/{source}"] = path.read_bytes()
    return outputs


def write_outputs(output: Path, files: dict[str, bytes]) -> list[Path]:
    output = output.resolve()
    targets = [output / name for name in files]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing file(s): " + ", ".join(existing))
    # Check every destination first, then create parents and files exclusively.
    output.mkdir(parents=True, exist_ok=True)
    try:
        for path, content in zip(targets, files.values()):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)
    except Exception:
        # Preserve files written by another process; remove only empty dirs we made
        # is deliberately avoided so failures never delete user data.
        raise
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate portable stdio MCP, Qoder and DSH bundle files without changing existing config/profile files."
    )
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT, help="UGA checkout root (default: this checkout)")
    parser.add_argument("--python", dest="python", type=Path, default=Path(sys.executable), help="Python interpreter to launch")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "uga-mcp-setup", help="new output directory")
    parser.add_argument("--server-name", default="uga_lumine2", help="MCP server name")
    args = parser.parse_args(argv)
    try:
        files = build_outputs(args.project, args.python, args.server_name)
        paths = write_outputs(args.output, files)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Generated files (existing files and DSH profile were not modified):")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
