# How the current training loop behaves

Measured or derived from the code. Updated 2026-12-11, after #4, #3, #7, #1 and #2. This page records the
**behavioural consequences** that matter when interpreting results.

- **Training schedule (#4):** one step of batch 64 every 16 decisions, once the replay memory holds ≥1,024 transitions.
  The first step is at decision 1,040: 1,185 steps per 20,000 decisions and ~2,435 per 40,000. Until #4, it was one
  step of 1,024 every 1,024 decisions (18 steps per 20k).
- **Future rewards switch on after 51,200 samples trained**, around decision 13,800. Runs much shorter than that only
  learn immediate reward. Tuning this is #35.
- **Action temperature (#3)** anneals from 1.0 towards 0.1 with `EPS_DECAY = 1,000,000`, so it is ~0.98 at 20k
  decisions and ~0.96 at 40k: behaviour stays close to temperature 1 within a benchmark.
- **Target network runs in eval mode (#7);** the encoder no longer adds raw tile IDs (#1); no batch-mixing
  attention (#2).
- **Reward vs metrics:** the reward pays for game progress, not exploration. #1 made every seed fetch its starter
  Pokémon but explore far fewer tiles. The owner's view (2026-12-11) is that the exploration metrics are misaligned
  with the reward rather than the network getting worse. Weigh game-progress measures alongside tiles.
- **Resuming with `python pokered.py`:** loading `memory.pkl` (~700 MB) and the checkpoints took **~110 s** before
  "Reloaded past state!" and the first decision (measured 2026-12-10, machine otherwise idle). After that it plays at
  ~2 decisions/s. Under heavy load it made no decisions within 150 s, so allow a few minutes.
