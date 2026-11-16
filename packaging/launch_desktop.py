#!/usr/bin/env python3
"""Desktop launcher for the Crop Image Classification Streamlit app.

Spawns the Streamlit server as a child process, waits for its health endpoint,
then opens the app in a native window (pywebview, if installed) or the default
web browser. Standard library only; ``pywebview`` is an optional extra.

Usage
-----
    python packaging/launch_desktop.py                 # browser/window on :8501
    python packaging/launch_desktop.py --port 8600     # custom port
    python packaging/launch_desktop.py --no-browser    # headless, no auto-open
    python packaging/launch_desktop.py --streamlit-bin /path/to/streamlit

Shutdown
--------
SIGINT / SIGTERM (and normal interpreter exit) terminate the child Streamlit
process, so the desktop session never leaves a stray server behind.
"""

from __future__ import annotations

import argparse
import atexit
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Entry-point bootstrap: make the project root importable (config, src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"

HEALTH_URL_TEMPLATE = "http://127.0.0.1:{port}/_stcore/health"
HEALTH_TIMEOUT_S = 60.0
HEALTH_POLL_INTERVAL_S = 0.5
CHILD_TERM_GRACE_S = 5.0

_child: subprocess.Popen | None = None
_shutdown_done = False


def status(message: str) -> None:
    """Print a clear, flushable status line."""
    print(f"[launch] {message}", flush=True)


def build_command(args: argparse.Namespace) -> list[str]:
    """Build the Streamlit server command line."""
    streamlit_args = [
        "run",
        str(APP_PATH),
        "--server.headless",
        "false",
        "--server.port",
        str(args.port),
    ]
    if args.streamlit_bin:
        return [args.streamlit_bin, *streamlit_args]
    return [sys.executable, "-m", "streamlit", *streamlit_args]


def shutdown(reason: str = "shutdown") -> None:
    """Terminate the child Streamlit process exactly once (atexit/signal-safe)."""
    global _shutdown_done
    if _shutdown_done:
        return
    _shutdown_done = True

    if _child is None:
        return
    if _child.poll() is not None:
        return

    status(f"Stopping Streamlit server ({reason})…")
    try:
        _child.terminate()
        try:
            _child.wait(timeout=CHILD_TERM_GRACE_S)
        except subprocess.TimeoutExpired:
            status("Child did not exit in time; killing it.")
            _child.kill()
            _child.wait(timeout=CHILD_TERM_GRACE_S)
    except OSError as exc:  # pragma: no cover - defensive
        status(f"Warning: could not stop child process: {exc}")


def _handle_signal(signum: int, _frame: object) -> None:
    """SIGINT/SIGTERM handler: clean shutdown, then exit."""
    name = signal.Signals(signum).name
    shutdown(f"received {name}")
    status("Bye.")
    raise SystemExit(0)


def wait_until_healthy(url: str, timeout_s: float) -> bool:
    """Poll the Streamlit health endpoint until it answers or timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _child is not None and _child.poll() is not None:
            status(f"Streamlit exited early with code {_child.returncode}.")
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(HEALTH_POLL_INTERVAL_S)
    return False


def run_forever() -> int:
    """Keep the launcher alive until the child (or the user) stops it."""
    assert _child is not None
    try:
        while _child.poll() is None:
            time.sleep(0.5)
        status(f"Streamlit server exited with code {_child.returncode}.")
        return int(_child.returncode or 0)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        shutdown("keyboard interrupt")
        return 0


def open_ui(url: str) -> None:
    """Open the app in a pywebview window when available, else the browser."""
    if webbrowser.open(url):
        status(f"Opened {url} in the default browser.")
        return
    status(f"Could not open a browser automatically — open {url} manually.")


def open_ui_or_webview(url: str) -> bool:
    """Prefer a native pywebview window; fall back to the default browser.

    Returns True when a pywebview window was used (its closing ends the app),
    False when a background browser tab was opened instead.
    """
    try:
        import webview  # type: ignore[import-not-found]  # optional dependency
    except ImportError:
        open_ui(url)
        return False

    status("Opening native desktop window (pywebview)…")
    webview.create_window("Crop Image Classification", url, width=1280, height=860)
    webview.start()  # blocks until the window is closed
    status("Desktop window closed.")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="launch_desktop",
        description="Launch the Crop Image Classification app as a desktop experience.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port for the Streamlit server (default: 8501).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser/window; run the server only.",
    )
    parser.add_argument(
        "--streamlit-bin",
        default=None,
        help="Path to a streamlit executable to use instead of 'python -m streamlit'.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error(f"--port must be in 1..65535, got {args.port}")
    return args


def main(argv: list[str] | None = None) -> int:
    """Launch Streamlit, wait for readiness, open the UI, and supervise."""
    global _child

    args = parse_args(argv)

    if not APP_PATH.is_file():
        status(f"ERROR: app entry point not found at {APP_PATH}")
        return 1

    command = build_command(args)
    url = f"http://127.0.0.1:{args.port}"
    health_url = HEALTH_URL_TEMPLATE.format(port=args.port)

    status(f"Project root: {PROJECT_ROOT}")
    status(f"Starting Streamlit on {url} …")
    status(f"Command: {' '.join(command)}")

    # Clean shutdown on interpreter exit and on SIGINT/SIGTERM.
    atexit.register(shutdown, "interpreter exit")
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    _child = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        start_new_session=(os.name == "posix"),
    )

    status(f"Waiting for the server to become healthy (timeout {HEALTH_TIMEOUT_S:.0f}s)…")
    if not wait_until_healthy(health_url, HEALTH_TIMEOUT_S):
        status(f"ERROR: server was not healthy at {health_url} within {HEALTH_TIMEOUT_S:.0f}s.")
        shutdown("health check timeout")
        return 1

    status(f"Server ready at {url}")

    if args.no_browser:
        status("Browser auto-open disabled (--no-browser). Press Ctrl+C to stop.")
        return run_forever()

    if open_ui_or_webview(url):
        # pywebview window was closed by the user: stop the server and exit.
        shutdown("desktop window closed")
        status("Bye.")
        return 0

    # Browser mode: keep the launcher supervising the child until it stops.
    return run_forever()


if __name__ == "__main__":
    sys.exit(main())
