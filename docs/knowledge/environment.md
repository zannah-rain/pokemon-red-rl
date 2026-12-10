# Machine and emulator performance

## Machine (checked 2026-12-10)

- Windows 11, 12 logical cores, 15.8 GB RAM, Windows commit limit 25.6 GB. Other programs typically use ~12 GB of
  commit, so **~13 GB is realistically available**.
- Python 3.10.3 venv in `.venv/`; torch 2.1.0 **CPU build** (`torch.cuda.is_available()` is False). The GPU code path
  has never been exercised and is known to be broken (issue #11).
- Windows has crash reports for two **WHEA_UNCORRECTABLE_ERROR (0x124)** blue screens, with dumps dated 2025-10-25
  and 2025-10-28. These are hardware-level errors, often from heat or instability under sustained load. Not
  investigated; worth keeping in mind if long training runs crash the machine.

## Emulator speed (measured 2026-12-10)

- `pokered.py` never sets an emulation speed, and PyBoy 1.6.7 defaults to `set_emulation_speed(1)` (real time,
  60 fps). Training therefore plays at **~2 decisions/s** (30 frames per decision).
- Headless, `sound=False`, `set_emulation_speed(0)`: **~3,300 frames/s ≈ 109 decisions/s** on one core, without
  network inference.
- See issue #20 for throughput improvements.
