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
import urllib.error
import urllib.parse
import urllib.request

PORT = 8790


def search_works(timeout=900):
    """Load the image model for real (downloading it on a fresh machine) and run a search: catches
    builds whose model can't load on this OS (e.g. reading its files in the wrong text encoding)."""
    end = time.time() + timeout
    base = f"http://127.0.0.1:{PORT}"
    while time.time() < end:
        try:
            with urllib.request.urlopen(base + "/api/search?q=" + urllib.parse.quote("a dog on the beach"),
                                        timeout=600) as r:
                json.load(r)
            print("Search works: the model loaded.")
            return True
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if "couldn't be loaded" in body or "failed to load" in body:
                print("The model failed to load:", body[:2000])
                return False
            time.sleep(5)                      # e.g. 409 while the model is still downloading
        except Exception:
            time.sleep(5)
        try:
            with urllib.request.urlopen(base + "/api/status", timeout=5) as r:
                st = json.load(r)
            if str(st.get("model_state", "")).startswith("failed"):
                print("The model failed to load:", st["model_state"])
                return False
        except Exception:
            pass
    print("Search didn't answer in time.")
    return False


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
                # LUMEN_SMOKE_SEARCH=0 skips loading the model (a 1.5 GB download into the throwaway library).
                ok = os.environ.get("LUMEN_SMOKE_SEARCH", "1") == "0" or search_works()
                return 0 if ok else 1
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
