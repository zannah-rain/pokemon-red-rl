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
- GPU support (issue #11, 2026-12-11): `RunConfig.device="auto"` and `benchmark.py --device {cpu,cuda}`.
  - A 3,000-decision `learn` seed takes 95 s on the GPU against 212 s on CPU (2.2×).
  - **GPU runs are not yet repeatable:** two same-seed runs diverge right after the first training step and end at
    105 vs 106 tiles. Deterministic-algorithm settings are part of issue #36. Until then, compare GPU results across
    seeds, not runs.
- Windows has crash reports for two **WHEA_UNCORRECTABLE_ERROR (0x124)** blue screens, with dumps dated 2025-10-25
  and 2025-10-28. These are hardware-level errors, often from heat or instability under sustained load. Not
  investigated; worth keeping in mind if long training runs crash the machine.

## Emulator speed (measured 2026-12-10)

- `pokered.py` never sets an emulation speed, and PyBoy 1.6.7 defaults to `set_emulation_speed(1)` (real time,
  60 fps). Training therefore plays at **~2 decisions/s** (30 frames per decision).
- Headless, `sound=False`, `set_emulation_speed(0)`: **~3,300 frames/s ≈ 109 decisions/s** on one core, without
  network inference.
- See issue #20 for throughput improvements.
