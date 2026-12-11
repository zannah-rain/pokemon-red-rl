# Benchmarking

Harness: [benchmark.py](../../benchmark.py) (issue #32). Results log: [benchmarks/RESULTS.md](../../benchmarks/RESULTS.md).

## Runs are fully deterministic per seed (verified 2026-12-10)

The same seed gives **byte-identical metric CSVs** (all columns except `wall_seconds`). Different seeds give
different results. Checked for:
- `random` policy: 2 seeds × 2,000 decisions, each run twice.
- `learn` policy: 2 seeds × 2,100 decisions, each run twice. This includes the first training step at decision 2,048.
  A third, separate run of seed 0 also matched.

Why it works: the emulator is deterministic given its inputs, and `pokered.run()` seeds `random`, `numpy` and `torch`
when `RunConfig.seed` is set. Each seed runs in a separate process with a fixed thread count (`--threads`, default 4).

**Implications:**
- Differences between two runs with the same seed come from code changes, not noise. A change that should not alter
  behaviour (a refactor) can be verified by comparing CSVs from the same seed.
- Run-to-run variation only comes from **different seeds**, so judge changes across several seeds, never from one seed.
- **The agreed standard is 3 seeds × 40,000 decisions** (owner decision 2026-12-11). The owner prefers longer runs to
  more seeds, so that learning effects show. It was 3 × 20,000 until then, so results before that date are 20k runs.
- Determinism has been checked on this machine only: CPU (torch 2.1, 4 threads) and, since #36, the RTX 2060 GPU.
  On the GPU, two same-seed 3,000-decision runs (123 training steps) gave identical CSVs.
- **CPU and GPU runs of the same seed differ** (different kernels), so a GPU result is only comparable with other GPU
  results. Since #36, benchmarks run on the GPU by default; RESULTS.md entries say which device was used.
- A different thread count may break exact reproducibility.

## Memory: learning seeds run in parallel since #4 (~1.5 GB each)

**Current state (measured 2026-12-11, after #4):** with a training batch of 64 every 16 decisions, each `learn`
worker peaks at **~1.45 GB** (Win32 `PeakPageFileUsage`, polled every 2 s). Three seeds ran in parallel without
trouble, so `benchmark.py run` now runs all seeds at once by default. The history below explains the old
one-at-a-time rule and the per-sample cost.

### Before #4: ~9 GB per worker (measured 2026-12-10)

A single `learn` worker uses ~0.7 GB while playing, then peaks at **~9.3 GB during a training step** (batch 1,024),
measured as Windows commit charge sampled every 5 s. Running two `learn` seeds at once exceeded the machine's commit
limit (25.6 GB, of which ~12 GB was used by other programs). Both workers died silently mid-run, and another failed
at `import torch` with `WinError 1455: The paging file is too small`. The harness therefore defaults to
`--max-parallel 1` for `learn`.

**What the memory is (measured 2026-12-10, correcting an earlier guess):** I first attributed the spike mostly to the
unused gradient loop in issue #6. Measuring showed that was wrong. Peak memory grows roughly **in proportion to batch
size** (~7.6 MB per sample before #6, ~6 MB after), so it's mostly the batched forward/backward pass. The #6 loop
accounted for only ~20% (batch 256: 1.94 GB → 1.52 GB). Smaller training batches (issue #4) are what bring memory
down. Measured with a one-step script on synthetic data, reading the process's peak commit
(`K32GetProcessMemoryInfo`), one fresh process per measurement.

**After #6, at batch 1,024 (measured 2026-12-11, 3 repeats):** a step takes 30.9 s instead of 37.2 s (−17%) and peaks
at 5.7 GB instead of 8.8 GB (−35%). Losses and gradients are bit-identical to before in eval mode. A full 20k-decision
`learn` seed fell from ~19.8 to ~15.5 minutes.

**Gotcha, benchmarking a branch from a worktree:** running `python .worktrees/X/benchmark.py run ...` from the main
folder correctly runs the worktree's code and keeps the ROM and `benchmarks/results/` paths in the main folder. But
`meta.json`'s `git_commit` records the *current directory's* HEAD, not the worktree's. Trust the command, not that
field, until this is fixed.

## Timings (this machine, 2026-12-10)

- **GPU (after #36, 2026-12-11):**
  - A training step at batch 64 takes a median **389 ms** on the RTX 2060 in deterministic mode (296 ms without
    determinism; 1,205 ms on CPU). Action selection takes 5.1 ms (6.6 ms on CPU).
  - **3 parallel `learn` seeds × 20,000 decisions take ~19 minutes** (CPU: 59).
  - During that run the GPU reached 82 °C at most (mean 78 °C, mean utilisation 76%), used 2.6 GB of VRAM in total,
    and was mostly limited by its software power cap (throttle reason 0x4), which is normal for a laptop. No crashes.
- **Current (after #4, 2026-12-11):** a 20,000-decision `learn` seed does 1,185 training steps at batch 64 (the first at
  decision 1,040) and takes **~59 minutes with 3 seeds in parallel** (4 threads each on 6 cores). A 3,000-decision
  check (123 steps) takes ~6.6 minutes. The bullets below describe the pre-#4 schedule.
- `random` policy: ~2,000 decisions per 28 s (~70 decisions/s with metric logging), so ~5 min per 20,000-decision seed.
- `learn` policy: 2,100 decisions in ~83–108 s, including one training step of ~45–60 s. A 20,000-decision seed has
  18 training steps (the first is at decision 2,048, because training needs 1,024 stored transitions and only checks
  every 1,024 decisions).
- The training step was ~73 s when measured on synthetic data with other load present.

## Random-agent reference points (seed 0, fresh game)

A uniformly random agent:
- leaves Oak's intro and first moves at decisions ~196–264 (3 seeds)
- has a starter Pokémon by decision 10,000
- reaches Route 1 by 20,000 (361 unique tiles, 6 maps)

These came from a standalone script before the harness existed. The harness baseline in RESULTS.md supersedes them.
