# Knowledge base

Verified findings from working on this project: things that took effort to establish and that future work
(human or agent) shouldn't have to rediscover. Each entry says **when** it was found and **how** it was established,
so it can be re-checked if the code or environment changes.

| Topic | File |
|---|---|
| Benchmark harness: determinism, memory limits, run times, baselines | [benchmarking.md](benchmarking.md) |
| Pokémon Red RAM addresses and game behaviour (intro, save file) | [game-and-ram.md](game-and-ram.md) |
| Machine and emulator performance | [environment.md](environment.md) |
| How the current training loop behaves (measured, not intended) | [training-loop.md](training-loop.md) |

## Maintaining it

- Add facts that were **measured or verified**, with the date and method. Mark anything unverified as such.
- Don't duplicate what the code, git history or GitHub issues already record. Link to them instead.
- When a fact stops being true (e.g. a fix changes a measurement), update the entry and note the date it changed,
  rather than deleting the history.
