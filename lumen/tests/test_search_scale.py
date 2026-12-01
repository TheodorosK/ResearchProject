import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.timeout(600)
def test_search_on_50k_photos_is_fast(tmp_path):
    """Full searches (literal, feeling + slots, dates) on 50,000 synthetic 768-dim photos. The roadmap
    target is 50 ms on a laptop; the limit here is looser because CI machines vary."""
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "bench_search.py"), "--photos", "50000"],
                         capture_output=True, text=True, timeout=600, cwd=ROOT,
                         env={**os.environ, "LUMEN_HOME": str(tmp_path), "LUMEN_EMBEDDER": "fake"})
    assert out.returncode == 0, out.stderr[-2000:]
    times = [float(line.split()[0]) for line in out.stdout.splitlines() if line.strip().endswith(("beach", "?", "rain", "2019"))]
    print(out.stdout)
    assert len(times) == 4
    assert max(times) < 250, out.stdout
