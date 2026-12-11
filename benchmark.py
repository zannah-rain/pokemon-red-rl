"""Benchmark harness: measure how far an agent gets from a fresh game in a fixed number of decisions.

Every run starts from a fresh game (a temporary copy of the ROM with no .ram save file), runs headless at
unlimited speed with fixed seeds, never writes checkpoints, and records progress metrics read from game RAM.

Usage:
    python benchmark.py run --name NAME --policy {random,frozen,learn} [--seeds 0 1 2] [--decisions 40000]
                            [--checkpoint-dir DIR] [--screenshots 1,5000,10000]
    python benchmark.py summarize NAME [NAME ...]

Results are written to benchmarks/results/NAME/ (one CSV and one log per seed). `summarize` prints a Markdown
table across seeds and saves a plot of unique tiles visited over time.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple

RESULTS_DIR = Path("benchmarks/results")
POLICIES = ("learn", "frozen", "random")  # Kept in sync with pokered.POLICIES (not imported, to keep this module light)

# Pokémon Red RAM addresses (pokered disassembly), checked against screenshots
RAM_CUR_MAP = 0xD35E
RAM_Y_COORD = 0xD361
RAM_X_COORD = 0xD362
RAM_PARTY_COUNT = 0xD163

# Every new game starts in the player's bedroom. On the title screen the map and position bytes read
# (0, 0, 0), which would wrongly count as Pallet Town, so nothing is counted until the map first reads as
# the bedroom. The game sets this during Oak's intro (checked: about decision 23 with 30 frames per decision),
# and the position then stays on the start tile (3, 6) until the player gains control, so the only thing
# counted early is the start tile itself.
START_MAP_REDS_HOUSE_2F = 38

CSV_FIELDS = ["decision", "unique_tiles", "unique_maps", "party", "first_party_decision", "pokedex_seen",
              "pokedex_caught", "badges", "score", "train_steps", "wall_seconds", "map_id", "x", "y"]


@dataclass
class ProgressTracker:
    """Counts unique tiles and maps visited, starting once the player first appears in their bedroom."""
    started: bool = False
    tiles: Set[Tuple[int, int, int]] = field(default_factory=set)
    maps: Set[int] = field(default_factory=set)
    first_party_decision: Optional[int] = None

    def update(self, decision: int, map_id: int, x: int, y: int, party: int) -> None:
        if not self.started:
            if map_id != START_MAP_REDS_HOUSE_2F:
                return
            self.started = True
        self.tiles.add((map_id, x, y))
        self.maps.add(map_id)
        if party > 0 and self.first_party_decision is None:
            self.first_party_decision = decision


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


# ---------------------------------------------------------------------------------------------------------
# Worker: one seed in one process
# ---------------------------------------------------------------------------------------------------------

def run_worker(policy: str, seed: int, decisions: int, out_dir: Path, checkpoint_dir: Optional[Path],
               rom_path: Path, log_every: int, screenshots: List[int], threads: int, device: str = "auto") -> None:
    import torch
    import pokered  # Imported here so tests and `summarize` don't need the emulator or torch

    device = pokered.resolve_device(device).type  # Record the device actually used in meta.json

    torch.set_num_threads(threads)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = ProgressTracker()
    rows = []
    start = time.time()
    screenshot_set = set(screenshots)

    def on_decision(info: "pokered.DecisionInfo") -> None:
        game = info.game
        map_id, x, y = game.get_memory_value(RAM_CUR_MAP), game.get_memory_value(RAM_X_COORD), game.get_memory_value(RAM_Y_COORD)
        party = game.get_memory_value(RAM_PARTY_COUNT)
        tracker.update(info.decision, map_id, x, y, party)

        if info.decision in screenshot_set:
            name = f"shot_d{info.decision}_map{map_id}_x{x}_y{y}_party{party}.png"
            game.botsupport_manager().screen().screen_image().save(out_dir / f"seed{seed}_{name}")

        if info.decision % log_every == 0 or info.decision == decisions:
            pokedex = info.wrapper.get_pokedex()
            rows.append({
                "decision": info.decision,
                "unique_tiles": len(tracker.tiles),
                "unique_maps": len(tracker.maps),
                "party": party,
                "first_party_decision": tracker.first_party_decision if tracker.first_party_decision is not None else "",
                "pokedex_seen": pokedex.get_number_pokemon_seen(),
                "pokedex_caught": pokedex.get_number_pokemon_caught(),
                "badges": info.player_data.num_badges,
                "score": info.score,
                "train_steps": info.train_steps,
                "wall_seconds": round(time.time() - start, 1),
                "map_id": map_id, "x": x, "y": y,
            })

    with tempfile.TemporaryDirectory(prefix="pokered_bench_") as tmp:
        tmp = Path(tmp)
        fresh_rom = tmp / "rom.gb"
        shutil.copyfile(rom_path, fresh_rom)  # No .ram file beside it, so the game starts with no save
        config = pokered.RunConfig(
            rom_path=fresh_rom,
            window_type="headless",
            sound=False,
            emulation_speed=0,
            checkpoint_dir=checkpoint_dir if checkpoint_dir is not None else tmp / "no_checkpoint",
            memory_path=tmp / "memory.pkl",  # Never exists: replay memory always starts empty
            game_state_path=tmp / "game.pkl",  # Never exists: always a fresh game
            save_checkpoints=False,
            max_decisions=decisions,
            seed=seed,
            device=device,
            policy=policy,
            plot=False,
            save_cartridge_ram_on_exit=False,
            on_decision=on_decision,
        )
        pokered.run(config)

    with open(out_dir / f"seed{seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / f"seed{seed}.meta.json", "w") as f:
        json.dump({"policy": policy, "seed": seed, "decisions": decisions,
                   "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
                   "device": device, "git_commit": _git_commit(), "wall_seconds": round(time.time() - start, 1)}, f, indent=2)


# ---------------------------------------------------------------------------------------------------------
# Orchestrator: runs each seed in its own process, in parallel
# ---------------------------------------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace) -> int:
    out_dir = RESULTS_DIR / args.name
    if out_dir.exists() and any(out_dir.glob("seed*.csv")) and not args.overwrite:
        print(f"{out_dir} already has results; pass --overwrite to replace them.")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    # Since #4 (training batch 64), a learning worker peaks at ~1.5 GB, so all seeds run at once by default (see
    # docs/knowledge/benchmarking.md). Lower --max-parallel if memory is short: workers that run out die silently.
    max_parallel = args.max_parallel or len(args.seeds)

    pending = list(args.seeds)
    running = []
    failed = []
    while pending or running:
        while pending and len(running) < max_parallel:
            seed = pending.pop(0)
            cmd = [sys.executable, __file__, "worker", "--policy", args.policy, "--seed", str(seed),
                   "--decisions", str(args.decisions), "--out", str(out_dir), "--rom", str(args.rom),
                   "--log-every", str(args.log_every), "--threads", str(args.threads), "--device", args.device,
                   "--screenshots", ",".join(str(s) for s in args.screenshots)]
            if args.checkpoint_dir:
                cmd += ["--checkpoint-dir", str(args.checkpoint_dir)]
            log = open(out_dir / f"seed{seed}.log", "w")
            running.append((seed, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"Started seed {seed} (log: {out_dir / f'seed{seed}.log'})", flush=True)
        seed, proc, log = running.pop(0)
        proc.wait()
        log.close()
        print(f"Seed {seed} finished (exit code {proc.returncode})", flush=True)
        if proc.returncode != 0:
            failed.append(seed)
    if failed:
        print(f"Seeds {failed} failed; see their logs in {out_dir}")
        return 1
    print(f"Done. Results in {out_dir}")
    return 0


# ---------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------

def load_run(name: str) -> List[List[dict]]:
    runs = []
    for path in sorted((RESULTS_DIR / name).glob("seed*.csv")):
        with open(path, newline="") as f:
            runs.append(list(csv.DictReader(f)))
    if not runs:
        raise FileNotFoundError(f"No seed CSVs found in {RESULTS_DIR / name}")
    return runs


def _fmt(values: List[float], decimals: int = 0) -> str:
    if not values:
        return "–"
    mean = sum(values) / len(values)
    return f"{mean:.{decimals}f} ({min(values):.{decimals}f}–{max(values):.{decimals}f})"


def summarize_runs(names: List[str]) -> str:
    header = ("| Run | Seeds | Unique tiles | Unique maps | Got a Pokémon | Decisions to first Pokémon | "
              "Pokédex seen | Badges | Score | Tiles AUC | Minutes |")
    lines = [header, "|" + "---|" * 11]
    for name in names:
        seeds = load_run(name)
        final = [rows[-1] for rows in seeds]
        firsts = [int(r["first_party_decision"]) for r in final if r["first_party_decision"]]
        auc = [sum(int(r["unique_tiles"]) for r in rows) / len(rows) for rows in seeds]
        lines.append("| " + " | ".join([
            name,
            str(len(seeds)),
            _fmt([int(r["unique_tiles"]) for r in final]),
            _fmt([int(r["unique_maps"]) for r in final]),
            f"{len(firsts)}/{len(seeds)}",
            _fmt(firsts),
            _fmt([int(r["pokedex_seen"]) for r in final]),
            _fmt([int(r["badges"]) for r in final]),
            _fmt([float(r["score"]) for r in final]),
            _fmt(auc),
            _fmt([float(r["wall_seconds"]) / 60 for r in final], 1),
        ]) + " |")
    lines.append("")
    lines.append("Values are mean (min–max) across seeds, at the final decision. Tiles AUC is the mean number of "
                 "unique tiles across the logged points, rewarding runs that explore early.")
    return "\n".join(lines)


def plot_runs(names: List[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in names:
        seeds = load_run(name)
        n = min(len(rows) for rows in seeds)
        xs = [int(seeds[0][i]["decision"]) for i in range(n)]
        ys = [[int(rows[i]["unique_tiles"]) for rows in seeds] for i in range(n)]
        ax.plot(xs, [sum(v) / len(v) for v in ys], label=name)
        ax.fill_between(xs, [min(v) for v in ys], [max(v) for v in ys], alpha=0.2)
    ax.set_xlabel("Decision")
    ax.set_ylabel("Unique tiles visited")
    ax.set_title("Unique tiles visited (mean, min–max band across seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# ---------------------------------------------------------------------------------------------------------

def _int_list(text: str) -> List[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--policy", choices=POLICIES, required=True)
        p.add_argument("--decisions", type=int, default=40_000)  # The agreed standard: 3 seeds x 40k
        p.add_argument("--checkpoint-dir", type=Path, default=None,
                       help="Load network checkpoints from here (read-only). Omit for a freshly initialised network.")
        p.add_argument("--rom", type=Path, default=Path("roms/Pokemon - Red Version (USA, Europe) (SGB Enhanced).gb"))
        p.add_argument("--log-every", type=int, default=500)
        p.add_argument("--threads", type=int, default=4, help="Torch threads per seed process")
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                       help="Device for the networks and training (default: CUDA if available). Replay memory stays on "
                            "the CPU. CPU and GPU runs of the same seed differ, so compare like with like")
        p.add_argument("--screenshots", type=_int_list, default=[], help="Comma-separated decisions to screenshot")

    p_run = sub.add_parser("run", help="Run a benchmark (one process per seed)")
    add_common(p_run)
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument("--max-parallel", type=int, default=None,
                       help="Seeds to run at once (default: all; a learn worker peaks at ~1.5 GB RAM)")

    p_worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    add_common(p_worker)
    p_worker.add_argument("--seed", type=int, required=True)
    p_worker.add_argument("--out", type=Path, required=True)

    p_sum = sub.add_parser("summarize", help="Print a Markdown summary table and save a plot")
    p_sum.add_argument("names", nargs="+")

    args = parser.parse_args(argv)
    if args.command == "run":
        return run_benchmark(args)
    if args.command == "worker":
        run_worker(args.policy, args.seed, args.decisions, args.out, args.checkpoint_dir, args.rom,
                   args.log_every, args.screenshots, args.threads, args.device)
        return 0
    print(summarize_runs(args.names))
    plot_path = RESULTS_DIR / f"summary_{'_vs_'.join(args.names)}.png"
    plot_runs(args.names, plot_path)
    print(f"\nPlot saved to {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
