# Pokémon Red RL agent

An experimental reinforcement-learning agent that learns to play Pokémon Red from scratch. It runs the game in the [PyBoy](https://github.com/Baekalfen/PyBoy) Game Boy emulator, looks at the screen as a grid of tiles and presses buttons. It learns from a mix of game progress and intrinsic motivation (novelty and curiosity).

This is a personal research project. It is still in progress and is not a polished library.

## How it works

**Environment loop** ([pokered.py](pokered.py))
- The agent makes one decision every 30 emulator frames. It presses one of 8 buttons (Up, Down, Left, Right, A, B, Start, Select), holds it for 5 frames, then releases it.
- The observation is PyBoy's 18×20 *game area*: the tile ID shown in each 8×8 cell of the screen. Alongside it the agent gets a one-hot encoding of its previous button press.
- Every transition goes into a replay memory of 100,000 entries. Every 1,024 decisions the agent pauses play, takes a training step on a batch of 1,024 transitions sampled in time order, then soft-updates its target network.

**Network** ([player_network.py](player_network.py))
- A learned embedding for each tile ID, followed by three residual convolution blocks with average pooling. This produces a 512-dimensional image encoding.
- Fully connected layers, a self-attention layer and an LSTM to carry memory between decisions.
- One Q-value head *per objective*. Each Q head has a twin head that estimates how wrong that Q value tends to be, and this uncertainty estimate is used as an optimism bonus to drive exploration.
- A decoder that predicts the next screen's tile embeddings from the internal state and the chosen button (a learned world model).

**Objectives** ([player.py](player.py), [calculate_score.py](calculate_score.py)). The agent chooses actions using a weighted sum of:

| Objective | Signal |
|---|---|
| Score (`S`) | Change in a game-progress score: badges, Pokédex seen/caught counts, and party stats, levels, experience, moves, HP and status read from game RAM. |
| Novelty (`OSMD`, `ODMD`) | How far each state is from the closest earlier state in the same training batch, measured at two depths of the network. |
| Curiosity (`UE`) | How badly the world model predicted the next screen. |

Actions are sampled stochastically from these combined values.

## Setup

Requirements: Python 3.10 (other 3.x versions are untested) and a legally obtained Pokémon Red ROM.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**ROM:** this repository does not include the game, and never will. Dump your own cartridge and place the ROM at:

```
roms/Pokemon - Red Version (USA, Europe) (SGB Enhanced).gb
```

## Running

```bash
python pokered.py
```

This opens the emulator window and a live matplotlib plot of training losses. Each decision prints a line to the console with the chosen button and its predicted value for each objective.

The script saves checkpoints to the working directory every 5,120 decisions and resumes from them automatically when restarted:

| File | Contents |
|---|---|
| `player.pkl`, `target.pkl`, `player_opt.pkl` | Online network, target network and optimizer state |
| `memory.pkl` | Replay memory (can reach ~700 MB) |
| `game.pkl` | Emulator save state |
| `player_network_info.json` | Training step counter |

To start a fresh run, delete these files.

Hyperparameters are constants at the top of [pokered.py](pokered.py). The objective weights are set in the `outputs=[...]` list passed to `Player.create_player`.

## Benchmarking

[benchmark.py](benchmark.py) measures how far an agent gets from a **fresh game** in a fixed number of decisions. It uses a temporary copy of the ROM with no save file, runs headless at unlimited speed with fixed seeds, and never writes checkpoints. Each seed runs in its own process.

```bash
# Policies: random (uniform buttons), frozen (play without training), learn (train from scratch, as pokered.py does)
python benchmark.py run --name random-baseline --policy random --seeds 0 1 2 --decisions 20000
python benchmark.py run --name old-checkpoint --policy frozen --checkpoint-dir . --seeds 0 1 2
python benchmark.py summarize random-baseline old-checkpoint
```

It records unique map tiles visited, unique maps entered, party size, Pokédex counts, badges and the game-progress score every 500 decisions. Raw results go to `benchmarks/results/` (not committed), and summary tables are recorded in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## Project layout

| File | Purpose |
|---|---|
| [pokered.py](pokered.py) | Entry point: emulator loop, action execution, checkpointing |
| [player.py](player.py) | Agent: action selection, replay sampling, losses, target-network updates |
| [player_network.py](player_network.py) | Neural network definition |
| [calculate_score.py](calculate_score.py) | Game-progress score from RAM |
| [replay_memory.py](replay_memory.py) | Replay buffer |
| [convolution.py](convolution.py), [self_attention.py](self_attention.py) | Network building blocks |
| [plot_stats.py](plot_stats.py) | Live training plots |
| [benchmark.py](benchmark.py) | Benchmark harness (fresh-game, fixed-budget runs) |
| [tests/](tests/) | Unit tests |

## Status

This is a work in progress. The training setup is still changing, so expect breaking changes, checkpoints that stop loading between versions, and rough edges. It uses an NVIDIA GPU when a CUDA build of PyTorch is installed, and the CPU otherwise.

## License and disclaimer

The code is released under the [MIT License](LICENSE).

This project is not affiliated with or endorsed by Nintendo, Game Freak, Creatures Inc. or The Pokémon Company. Pokémon and Pokémon Red are trademarks of their respective owners. No game ROMs or game assets are included or distributed.
