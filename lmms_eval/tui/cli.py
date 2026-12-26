#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from lmms_eval.entrypoints.host_check import is_loopback


def wait_for_server(url: str, timeout: float = 30.0) -> bool:
    import urllib.error
    import urllib.request

    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(f"{url}/health", timeout=1)
            return True
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.3)
    return False


def check_web_built() -> bool:
    dist_dir = Path(__file__).parent / "web" / "dist"
    return (dist_dir / "index.html").exists()


def build_web_ui() -> bool:
    web_dir = Path(__file__).parent / "web"
    if not (web_dir / "package.json").exists():
        print("Web UI source not found", file=sys.stderr)
        return False

    print("Building web UI...")

    if not (web_dir / "node_modules").exists():
        result = subprocess.run(["npm", "install"], cwd=web_dir)
        if result.returncode != 0:
            print("Failed to install dependencies", file=sys.stderr)
            return False

    result = subprocess.run(["npm", "run", "build"], cwd=web_dir)
    if result.returncode != 0:
        print("Failed to build web UI", file=sys.stderr)
        return False

    return True


def main() -> int:
    port = int(os.environ.get("LMMS_SERVER_PORT", "8000"))
    host = os.environ.get("LMMS_SERVER_HOST") or "localhost"
    server_url = f"http://localhost:{port}"

    if not check_web_built():
        if not build_web_ui():
            return 1

    print(f"Starting LMMs-Eval Web UI on {server_url}")
    print(f"Server running at {server_url}")
    if not is_loopback(host):
        print(f"WARNING: listening on {host} without authentication. Anyone who can reach port {port} can run code as this user.", file=sys.stderr)
    print("Opening browser...")
    webbrowser.open(server_url)
    print("Press Ctrl+C to stop\n")

    server_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lmms_eval.tui.server:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
    )

    try:
        server_process.wait()
        return 0
    except KeyboardInterrupt:
        print("\nStopping server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
