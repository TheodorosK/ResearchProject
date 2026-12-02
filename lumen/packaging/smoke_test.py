"""Start the built desktop app and check it answers, so a build that crashes or hangs on launch fails CI.

    python packaging/smoke_test.py path/to/Lumen(.exe)

Runs with a throwaway library folder, no browser and no tray icon. On failure it prints the app's
output, its log and, if it hung, where each of its threads was.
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
    out_path = os.path.join(home, "smoke-output.txt")
    env = dict(os.environ, LUMEN_HOME=home, LUMEN_HANG_DUMP="60")
    flags = {"creationflags": 0x08000000} if os.name == "nt" else {}           # CREATE_NO_WINDOW
    out = open(out_path, "wb")
    started = time.time()
    proc = subprocess.Popen([exe, "--no-browser", "--no-tray", "--port", str(PORT)], env=env,
                            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **flags)
    ok = False
    try:
        end = time.time() + 150
        while time.time() < end:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=5) as r:
                    status = json.load(r)
                print(f"Lumen answered after {time.time() - started:.0f} s:",
                      {k: status.get(k) for k in ("version", "state")})
                ok = True
                return 0
            except Exception:
                time.sleep(2)
        print("Lumen did not answer. Exit code:", proc.poll())
        return 1
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        out.close()
        if not ok:
            for name in (out_path, os.path.join(home, "lumen.log")):
                if os.path.exists(name):
                    print(f"----- {os.path.basename(name)} -----")
                    print(open(name, encoding="utf-8", errors="replace").read()[-20000:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
