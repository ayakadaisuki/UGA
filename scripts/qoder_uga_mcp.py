"""Qoder desktop stdio entry point. No game or model calls on startup."""
from pathlib import Path
import os
import sys


def main() -> None:
    # Qoder may launch outside the workspace. Capture workers use `-m uga.session`.
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    from uga.mcp_server import MCPServer

    MCPServer(local_images=True).serve()


if __name__ == '__main__':
    main()
