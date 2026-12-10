# Benchmark results

Each entry is a summary produced by `python benchmark.py summarize ...`. All runs start from a **fresh game**
(no save file), run headless at unlimited speed for a fixed number of decisions (one decision = 30 frames), and
never write checkpoints. See [benchmark.py](../benchmark.py) for the exact metrics.

Values are mean (min–max) across seeds at the final decision.

<!-- New entries go at the top. Record: date, git commit, what changed, the command(s), and the table. -->

## 2026-12-10 · Random-agent baseline

- **Code:** `feat/32-benchmark-harness` (the harness as merged for #32). The random policy doesn't use the network,
  so this baseline stays valid until the score, metrics or decision timing change.
- **Command:** `python benchmark.py run --name baseline-random --policy random --seeds 0 1 2 --decisions 20000`
- **Notes:** every seed got its starter Pokémon (Pokédex caught = 1). Most of the score (~370) comes from that one
  party Pokémon's stats. This is the bar a learning agent has to beat.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline-random | 3 | 368 (321–402) | 5 (5–6) | 3/3 | 5723 (2629–10407) | 3 (2–4) | 0 (0–0) | 374 (372–378) | 239 (219–255) | 4.8 (4.8–4.9) |

Values are mean (min–max) across seeds, at the final decision. Tiles AUC is the mean number of unique tiles across the logged points, rewarding runs that explore early.

