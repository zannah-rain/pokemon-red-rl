# Benchmark results

Each entry is a summary produced by `python benchmark.py summarize ...`. All runs start from a **fresh game**
(no save file), run headless at unlimited speed for a fixed number of decisions (one decision = 30 frames), and
never write checkpoints. See [benchmark.py](../benchmark.py) for the exact metrics.

Values are mean (min–max) across seeds at the final decision.

<!-- New entries go at the top. Record: date, git commit, what changed, the command(s), and the table. -->

## 2026-12-11 · #8 + #9: fixed reward scale (symlog) and correctly scaled uncertainty targets (`fix/8-9-reward-scaling`), GPU

- **Command:** `benchmark.py run --name fix89-learn --policy learn` (3 × 40k, defaults).
- **Result: passes by a wide margin.** Every seed beats the reference's best on tiles AUC (256–319 vs ≤192). All 3
  seeds got a Pokémon, the first by decision 3,491–16,673. This is the largest improvement of any change so far.
- **Size of the uncertainty bonus** (last 10k decisions, from the per-decision log): it is 8–10% of the action score,
  against 23–81% in the reference. The score head's uncertainty is now about the size of the score estimate itself,
  against up to 25× before.
- **Open problem (pre-existing):** once future rewards switch on (~decision 13,800), the score estimate keeps growing
  past what the rewards can support (seed 0 reaches ~100, while a symlog reward is at most ~6). Tracked separately.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| ref40k-main | 3 | 186 (157–211) | 4 (3–4) | 2/3 | 26478 (20577–32378) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 145 (121–192) | 34.0 (33.3–34.4) |
| fix89-learn | 3 | 421 (393–473) | 5 (5–6) | 3/3 | 9267 (3491–16673) | 3 (2–4) | 0 (0–0) | 376 (373–378) | 290 (256–319) | 35.6 (35.5–35.7) |


## 2026-12-11 · **Reference: 3 × 40,000 on `main`** (after #6, #4, #11, #36, #7, #3, #2, #1, #43), GPU

- **Command:** `benchmark.py run --name ref40k-main --policy learn` (defaults: seeds 0 1 2, 40,000 decisions, GPU,
  parallel). The code is `main` at `bdca21e` plus the #49 default change.
- **This is the reference for later changes** (the new 3 × 40k standard, #49). 2,435 training steps per seed;
  34 minutes for all 3.
- **Observation:** #1 and #2 together do worse at 20k decisions than either did alone on top of #3. Mean tiles at 20k
  are 156 (122, 209, 137), against #1 alone 203 and #2 alone 334. No seed had a Pokémon by 20k (first at 20,577 and
  32,378), against 3/3 for each alone. They were never benchmarked together; see the follow-up issue.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| ref40k-main | 3 | 186 (157–211) | 4 (3–4) | 2/3 | 26478 (20577–32378) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 145 (121–192) | 34.0 (33.3–34.4) |


## 2026-12-11 · #2 remove batch-mixing self-attention (`fix/2-remove-batch-attention`, on top of #3), GPU

- **Command:** `benchmark.py run --name fix2-gpu-learn --policy learn --seeds 0 1 2 --decisions 20000 --device cuda`
- **Mixed result, merged with the owner's approval:**
  - Final tiles 334 (283–402) are in #3's range, and 402 is the best seed so far.
  - Pokémon 3/3 and score 374 are better than #3's.
  - Tiles AUC 182 (146–211) is below #3's range, so early exploration is slower.
  - It ran 20% faster.

## 2026-12-11 · #3 action selection: standardised softmax, one sampling step, temperature 1 → 0.1 (`fix/3-action-selection`), GPU

- **Command:** `benchmark.py run --name fix3-gpu-learn --policy learn --seeds 0 1 2 --decisions 20000 --device cuda`
- **Mixed result, merged with the owner's approval:**
  - Tiles AUC 224 (202–235) beats #7's 212 (177–256).
  - Unique maps 4, 3, 6 against #7's 5, 5, 5: one seed stayed in 3 maps.

## 2026-12-11 · #1 encoder residual (`fix/1-encoder-residual`, on top of #3), GPU: merged by owner decision

- **Command:** `benchmark.py run --name fix1-gpu-learn --policy learn --seeds 0 1 2 --decisions 20000 --device cuda`
- **Failed the exploration rule:** tiles AUC 140 (119–176) and final tiles 203 (146–272), every seed below #3's worst.
  Better game progress: Pokémon 3/3, Pokédex seen 3, score 373.
- **Merged anyway, by the owner's decision:** it fixes a significant bug, and the owner judges that the exploration
  metrics are misaligned with the reward rather than that the network got worse. It was benchmarked on top of #3,
  then rebased onto #2 for merging.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| fix7-gpu-learn | 3 | 343 (316–382) | 5 (5–5) | 2/3 | 12067 (11755–12379) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 212 (177–256) | 18.7 (18.6–18.8) |
| fix3-gpu-learn | 3 | 329 (271–376) | 4 (3–6) | 2/3 | 9382 (4755–14010) | 2 (0–4) | 0 (0–0) | 250 (0–377) | 224 (202–235) | 21.0 (20.7–21.2) |
| fix1-gpu-learn | 3 | 203 (146–272) | 5 (4–5) | 3/3 | 8730 (6434–13048) | 3 (2–4) | 0 (0–0) | 373 (371–377) | 140 (119–176) | 22.2 (22.1–22.4) |
| fix2-gpu-learn | 3 | 334 (283–402) | 4 (4–5) | 3/3 | 9031 (4248–14771) | 2 (2–2) | 0 (0–0) | 374 (371–376) | 182 (146–211) | 16.8 (16.7–16.9) |


## 2026-12-11 · #7 target network in eval mode (`fix/7-target-eval`, `d73d5c5`), GPU

- **Command:** `python .worktrees/fix-7/benchmark.py run --name fix7-gpu-learn --policy learn --seeds 0 1 2 --decisions 20000 --device cuda`
  (`--device cuda` works around #43).
- **Result: passes.** The approved rule was "no worse than the reference seed range". It's better on every mean, and
  every seed's tiles AUC (177, 256, 203) is above the reference's lowest seed (113). Removing dropout noise from the
  bootstrap and prediction targets looks like a real gain, though 3 seeds can't prove it.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| f36-gpu-learn | 3 | 301 (267–370) | 5 (5–5) | 1/3 | 3491 (3491–3491) | 1 (0–2) | 0 (0–0) | 123 (0–370) | 164 (113–257) | 19.2 (18.8–19.4) |
| fix7-gpu-learn | 3 | 343 (316–382) | 5 (5–5) | 2/3 | 12067 (11755–12379) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 212 (177–256) | 18.7 (18.6–18.8) |


## 2026-12-11 · #36 deterministic GPU training (`feat/36-gpu-training`, `4006780`), **GPU (RTX 2060)**

- **Command:** `python .worktrees/fix-7/benchmark.py run --name f36-gpu-learn --policy learn --seeds 0 1 2 --decisions 20000 --device cuda`
  (all 3 seeds in parallel).
- **This is the GPU reference for later changes.** CPU and GPU runs of the same seed take different paths, so compare GPU
  results with this row and CPU results with `fix4-learn`.
- **Pass criteria:**
  - End-to-end at least 2× faster than CPU: ✓, **3.1×** (19.2 vs 59.3 minutes for 3 parallel seeds).
  - 3 seeds run in parallel: ✓ (RAM 2.7 GB per worker; 2.6 GB of VRAM in total).
  - Same-seed GPU runs repeatable: ✓, identical CSVs at 3,000 decisions.
  - Results within the CPU run's seed range: ✓ for the means (tiles 301 vs 242–341, tiles AUC 164 vs 129–279, score
    123 vs 0–377). Per seed, the tiles AUC of 2 GPU seeds (113, 123) is slightly below the CPU's lowest (129), while
    final tiles reach 370, above the CPU's highest. This looks like seed-to-seed spread rather than a device bug.
  - Thermals: GPU at most 82 °C, no crashes.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| fix4-learn (CPU) | 3 | 283 (242–341) | 5 (4–5) | 2/3 | 12287 (8709–15865) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 206 (129–279) | 59.3 (59.0–59.6) |
| f36-gpu-learn (GPU) | 3 | 301 (267–370) | 5 (5–5) | 1/3 | 3491 (3491–3491) | 1 (0–2) | 0 (0–0) | 123 (0–370) | 164 (113–257) | 19.2 (18.8–19.4) |


## 2026-12-11 · #4 train more often: batch 64 every 16 decisions (`fix/4`), CPU

- **Command:** `python .worktrees/fix-6/benchmark.py run --name fix4-learn --policy learn --seeds 0 1 2 --decisions 20000 --max-parallel 3`
  (the worktree was on `fix/4-train-more-often`; `meta.json`'s commit field is wrong, see #39).
- **What changed:** each seed now gets 1,185 training steps of 64 samples (75,840 samples) instead of 18 steps of 1,024
  (18,432 samples). The future-reward switch-on point is unchanged at 51,200 samples (#35).
- **Pass criteria:**
  - Training-step count matches the formula: ✓ (123 at 3,000 decisions, 1,185 at 20,000).
  - Parallel workers each under 2 GB: ✓ (1.45 GB peak).
  - Mean tiles AUC above #6's 183: ✓ (206).
  - At least 2/3 seeds above 183: ✓ (211, 279; seed 1: 129).
- **Notes:** the spread between seeds is still wide. Seed 1 is lower than every #6 seed and got no Pokémon, so
  score fell (249 vs 374). All 3 seeds ran in parallel in 59 minutes.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| fix6-learn | 3 | 246 (207–310) | 5 (4–6) | 3/3 | 10944 (6974–18236) | 2 (1–4) | 0 (0–0) | 374 (371–378) | 183 (158–201) | 15.6 each, one at a time |
| fix4-learn | 3 | 283 (242–341) | 5 (4–5) | 2/3 | 12287 (8709–15865) | 1 (0–2) | 0 (0–0) | 249 (0–377) | 206 (129–279) | 59.3 (59.0–59.6), in parallel |


## 2026-12-11 · #6 remove the unused player-network pass from the training loop (`fix/6`, `1a05d26`), CPU

- **Command:** `python .worktrees/fix-6/benchmark.py run --name fix6-learn --policy learn --seeds 0 1 2 --decisions 20000`,
  run from the main folder. `meta.json` wrongly records `7686981`, the main folder's commit; see the knowledge base.
- **Result: passes.** The learning result is within or above the baseline's seed range on every measure, and all
  3 seeds got a Pokémon (baseline: 1/3). This is a pure speed/memory change, so the improvement is most likely
  seed-to-seed luck: the dropout random stream shifts once the removed pass stops consuming it.
- **Speed:** seeds 0 and 1 took 15.5 and 15.7 minutes (baseline: 18.2–21.4). Seed 2's 912.8 minutes include the computer
  sleeping overnight; ignore it.
- **One training step at batch 1,024:** −17% time and −35% peak memory, with identical losses.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC |
|---|---|---|---|---|---|---|---|---|---|
| baseline-learn | 3 | 236 (95–323) | 4 (2–5) | 1/3 | 18158 (18158–18158) | 1 (0–2) | 0 (0–0) | 126 (0–377) | 169 (84–217) |
| fix6-learn | 3 | 246 (207–310) | 5 (4–6) | 3/3 | 10944 (6974–18236) | 2 (1–4) | 0 (0–0) | 374 (371–378) | 183 (158–201) |


## 2026-12-10 · Baselines on `main` (commit `0ce56b5`), CPU

- **Commands** (3 seeds × 20,000 decisions each):
  - `run --name baseline-frozen-fresh --policy frozen` (a freshly initialised network, no training)
  - `run --name baseline-frozen-old-checkpoint --policy frozen --checkpoint-dir .` (the owner's long-running
    checkpoint: 245 training steps ≈ 250k decisions; networks only, replay memory not loaded)
  - `run --name baseline-learn --policy learn` (train from scratch: 18 training steps per seed at batch 1,024).
    Seed 2 was interrupted by a shutdown and rerun from scratch; runs are deterministic per seed.
- **Findings:**
  - Learning from scratch ends roughly where the old checkpoint does, and both are **well below a random agent**.
  - Results vary a lot between seeds (95–323 tiles).
  - A fresh, untrained network is far worse than random: it gets stuck. This is consistent with the action-selection
    bug (#3) amplifying an untrained network's arbitrary preferences.
  - The old checkpoint clearly learned *something* (238 vs 127 tiles for a fresh network, and it gets the starter Pokémon).
- **Reference for:** #6, the first change benchmarked against this learning baseline.

| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | Pokédex seen | Badges | Score | Tiles AUC | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline-random | 3 | 368 (321–402) | 5 (5–6) | 3/3 | 5723 (2629–10407) | 3 (2–4) | 0 (0–0) | 374 (372–378) | 239 (219–255) | 4.8 (4.8–4.9) |
| baseline-frozen-fresh | 3 | 127 (92–186) | 3 (2–4) | 0/3 | – | 0 (0–0) | 0 (0–0) | 0 (0–0) | 96 (78–127) | 12.5 (11.7–13.1) |
| baseline-frozen-old-checkpoint | 3 | 238 (191–266) | 4 (4–4) | 3/3 | 8678 (4310–15225) | 2 (2–2) | 0 (0–0) | 374 (371–376) | 177 (161–190) | 13.4 (13.0–13.8) |
| baseline-learn | 3 | 236 (95–323) | 4 (2–5) | 1/3 | 18158 (18158–18158) | 1 (0–2) | 0 (0–0) | 126 (0–377) | 169 (84–217) | 19.8 (18.2–21.4) |

Values are mean (min–max) across seeds, at the final decision. Tiles AUC is the mean number of unique tiles across the logged points, rewarding runs that explore early.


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

