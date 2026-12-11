# Machine and emulator performance

## Machine (checked 2026-12-10)

- Windows 11, Intel i7-9750H (**6 physical cores**, 12 logical), 15.8 GB RAM, Windows commit limit 25.6 GB. Other programs typically use ~12 GB of
  commit, so **~13 GB is realistically available**.
- GPU: **NVIDIA RTX 2060, 6 GB**, driver 536.99 (CUDA 12.2).
- Python 3.10.3 venv in `.venv/`. Since 2026-12-11 it has **torch 2.1.0+cu121** (the CUDA build), installed from a
  locally downloaded wheel kept in `.wheels/` (gitignored, 2.5 GB):
  `pip install --no-deps .wheels/torch-2.1.0+cu121-cp310-cp310-win_amd64.whl`. The download times out with default
  pip settings; `--timeout 120 --retries 10` worked, and it pays to check the file size afterwards. Plain `pip install
  torch==2.1.0` on Windows gives the CPU build. **CPU results are byte-identical between the two builds**: a seed-0,
  3,000-decision `learn` run produced the same CSV.
- GPU support (issues #11 and #36, 2026-12-11): `RunConfig.device="auto"` and `benchmark.py --device {auto,cpu,cuda}`
  (default `auto` = the GPU when available).
  - `pokered.configure_determinism()` turns on PyTorch's deterministic mode on CUDA (`warn_only=True`, cuDNN deterministic,
    `CUBLAS_WORKSPACE_CONFIG=:4096:8`). With it, same-seed GPU runs are identical. Without it, they diverged after the
    first training step.
  - Deterministic mode costs ~30% of GPU training speed (389 vs 296 ms per step).
  - The decoder's bilinear `nn.Upsample` is documented as having no deterministic CUDA backward, but no warning
    appeared and the runs matched.
  - See [benchmarking.md](benchmarking.md) for timings and thermals.
- **Gotcha: CUDA lazy loading (issue #43, 2026-12-11).** If `torch.cuda.is_available()` runs before PyTorch's own CUDA
  init, PyTorch's `CUDA_MODULE_LOADING=LAZY` default is set too late and every kernel loads eagerly. Each GPU process
  then commits **~6.8 GB** of system memory instead of ~1.7 GB, and 3 parallel workers crash at start-up with
  `fatal: Memory allocation failure` / `CUDNN_STATUS_NOT_INITIALIZED`. `pokered.py` now sets the variable at import.
  Any new entry point that touches CUDA before importing `pokered` must set it too.
  `tests/test_cuda_memory.py` guards this.
- Windows has crash reports for two **WHEA_UNCORRECTABLE_ERROR (0x124)** blue screens, with dumps dated 2025-10-25
  and 2025-10-28. These are hardware-level errors, often from heat or instability under sustained load. Not
  investigated; worth keeping in mind if long training runs crash the machine.

## Emulator speed (measured 2026-12-10)

- `pokered.py` never sets an emulation speed, and PyBoy 1.6.7 defaults to `set_emulation_speed(1)` (real time,
  60 fps). Training therefore plays at **~2 decisions/s** (30 frames per decision).
- Headless, `sound=False`, `set_emulation_speed(0)`: **~3,300 frames/s ≈ 109 decisions/s** on one core, without
  network inference.
- See issue #20 for throughput improvements.
