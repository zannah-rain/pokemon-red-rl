# Notes for agents working on this repo

Experimental RL agent that learns to play Pokémon Red in the PyBoy emulator. Read [README.md](README.md) for what
the project does, and **[docs/knowledge/](docs/knowledge/README.md) for verified findings from earlier sessions**:
measurements, RAM addresses, gotchas. Add to the knowledge base whenever you establish something a future agent
would otherwise have to rediscover.

## How the owner wants work done

1. **Every bug or suggestion is tracked as a GitHub issue** on `zannah-rain/pokemon-red-rl` (private). Check for
   duplicates first. Include file/line permalinks, the failure scenario and a suggested fix. Label `bug` or
   `enhancement`.
2. **No implementation without an approved plan.** Before starting on an issue, present the problem, the proposed
   fix, and **how the outcome will be measured, with a pass criterion**. Wait for the owner's approval. Approval of
   one plan doesn't extend to other issues.
3. **Work on a feature branch** named after the issue (`fix/<n>-short-name`, `feat/<n>-short-name`). Merge into
   `main` only once the measured outcome meets the agreed criterion, and report the measurements. If it falls short,
   report back rather than merging.
4. A goal of the project is that the agent **learns from scratch**: benchmarks start from a fresh game, not a save.

## Commands

```bash
.venv/Scripts/python.exe -m pytest -q                       # unit tests (pip install -r requirements-dev.txt)
.venv/Scripts/python.exe benchmark.py run --name NAME --policy {random,frozen,learn} --seeds 0 1 2 --decisions 40000
.venv/Scripts/python.exe benchmark.py summarize NAME [NAME ...]
.venv/Scripts/python.exe pokered.py                         # the owner's long-running training (windowed, real time)
```

Windows machine with a Python 3.10 venv in `.venv/` and torch 2.1.0 built for CUDA 12.1 (RTX 2060). Benchmarks and training use the GPU when available (`--device cpu` to force CPU). CPU and GPU results of the same
seed differ, so only compare runs on the same device. PyBoy is pinned to 1.6.7 (its 2.x API differs).

## Don't

- Don't commit ROMs, `.ram` saves, `*.pkl` checkpoints or `benchmarks/results/`. They are copyrighted or large, and are gitignored.
- Don't modify, move or delete the owner's archived checkpoint in `archive/2025-10-29-checkpoint/` (`player.pkl`,
  `target.pkl`, `player_opt.pkl`, `memory.pkl` ~700 MB, `game.pkl`, `player_network_info.json`), any new checkpoints
  `pokered.py` writes to the repo root, or the ROM's `.ram` save. Benchmarks use temporary
  copies and never write checkpoints.
- Don't raise the training batch size or run more than ~3 `learn` seeds at once without checking memory: a worker
  peaks at ~1.5 GB of RAM at batch 64 on CPU, ~2.7 GB on the GPU (including the CUDA runtime), plus ~0.9 GB of VRAM (see [docs/knowledge/benchmarking.md](docs/knowledge/benchmarking.md)).
- When stopping a process you started, stop it by PID. Git Bash's `timeout` may not reliably stop a Windows python.exe.
