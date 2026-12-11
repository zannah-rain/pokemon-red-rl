"""Regression test for issue #43: a GPU process must not load every CUDA kernel up front."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent

# Runs in a fresh interpreter so CUDA initialises exactly as in a benchmark worker: resolve_device("auto") first.
SCRIPT = r"""
import ctypes, ctypes.wintypes as wt, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pokered
device = pokered.resolve_device("auto")
tmp = Path(tempfile.mkdtemp())
player = pokered.create_player(pokered.RunConfig(checkpoint_dir=tmp, memory_path=tmp / "m", game_state_path=tmp / "g", device="auto"))
class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wt.HANDLE
k.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
c = PMC(); c.cb = ctypes.sizeof(c); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
print(device.type, c.PeakPagefileUsage / 2**30)
"""


@pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="needs Windows and CUDA")
def test_auto_device_player_creation_commits_under_3_gb():
    env = {k: v for k, v in __import__("os").environ.items() if k != "CUDA_MODULE_LOADING"}
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(REPO)], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    device, peak_gb = out.stdout.split()[-2:]
    assert device == "cuda"
    assert float(peak_gb) < 3.0, f"peak commit {peak_gb} GB: CUDA kernels were loaded eagerly"
