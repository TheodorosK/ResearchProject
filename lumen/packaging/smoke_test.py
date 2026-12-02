"""Start the built desktop app and check it answers, so a build that crashes on launch fails CI.

    python packaging/smoke_test.py path/to/Lumen(.exe)

Runs with a throwaway library folder, no browser and no tray icon.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT = 8790


def main(exe):
    home = tempfile.mkdtemp(prefix="lumen-smoke-")
    env = dict(os.environ, LUMEN_HOME=home)
    # Like a double-click: no console attached, so stdout/stderr are missing in the app.
    flags = {"creationflags": 0x08000000} if os.name == "nt" else {}           # CREATE_NO_WINDOW
    proc = subprocess.Popen([exe, "--no-browser", "--no-tray", "--port", str(PORT)], env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    try:
        end = time.time() + 180
        while time.time() < end:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=5) as r:
                    status = json.load(r)
                print("Lumen answered:", {k: status.get(k) for k in ("version", "state")})
                return 0
            except Exception:
                time.sleep(2)
        print("Lumen did not start. Exit code:", proc.poll())
        log = os.path.join(home, "lumen.log")
        if os.path.exists(log):
            print(open(log, encoding="utf-8", errors="replace").read()[-5000:])
        return 1
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
