import argparse
import os
import sys
import threading
import webbrowser


def _ensure_streams():
    """The desktop app has no console (Windows .exe, macOS .app): sys.stdout and sys.stderr are None,
    and anything that prints or sets up logging (uvicorn does) would crash. Send them to a log file."""
    # Windows consoles and redirected output default to a legacy code page that has no ✨ or 📱:
    # never let a message crash Lumen.
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.stdout is not None and sys.stderr is not None:
        return
    from pathlib import Path

    home = Path(os.environ.get("LUMEN_HOME", Path.home() / ".lumen")).expanduser()
    try:
        home.mkdir(parents=True, exist_ok=True)
        log = open(home / "lumen.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        log = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


def _already_running(url) -> bool:
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(url + "/api/status", timeout=2) as r:
            return "ready" in json.load(r)
    except Exception:
        return False


def main():
    _ensure_streams()
    if os.environ.get("LUMEN_HANG_DUMP"):
        # Diagnostics (used by the build's smoke test): if still running after N seconds, write
        # where every thread is to stderr.
        import faulthandler

        faulthandler.dump_traceback_later(int(os.environ["LUMEN_HANG_DUMP"]), repeat=True, file=sys.stderr)
    frozen = getattr(sys, "frozen", False)
    parser = argparse.ArgumentParser(prog="lumen", description="Search your photos by describing them.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--lan", action="store_true",
                        help="also open Lumen to phones on your Wi-Fi (asks for a PIN; port + 1)")
    parser.add_argument("--tray", action=argparse.BooleanOptionalAction, default=frozen,
                        help="show a menu-bar/tray icon (default in the desktop app)")
    args = parser.parse_args()

    os.environ["LUMEN_PORT"] = str(args.port)
    url = f"http://127.0.0.1:{args.port}"
    if _already_running(url):
        # Opened again while it's running (a second double-click): show the running one.
        print(f"  Lumen is already running at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import uvicorn

    if args.lan:
        from . import db, lan

        db.init()
        db.set_setting("lan", "1")
        if not lan.pin_is_set():
            print(f"\n  📱 Phone access PIN: {lan.set_pin()}  (change it in Sources → Phone access)")

    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    print(f"\n  ✨ Lumen is running at {url}  (Ctrl+C to stop)\n")
    if args.lan:
        from . import lan

        print(f"  📱 On your phone (same Wi-Fi): http://{lan.lan_ip()}:{args.port + 1}\n")

    from .server import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    if args.tray:
        try:
            from . import tray

            threading.Thread(target=server.run, daemon=True).start()
            tray.run(url, on_quit=lambda: setattr(server, "should_exit", True))
            return
        except Exception as e:  # no tray available (e.g. a headless Linux box): carry on without it
            print(f"  (no tray icon: {e})")
    server.run()
