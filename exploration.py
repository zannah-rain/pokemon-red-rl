"""Unique map tiles and maps the player has visited, read from game RAM (issues #29, #30).

Shared by the reward (calculate_score.py) and the benchmark (benchmark.py), so the agent is rewarded for exactly what
the benchmark measures. Kept free of torch and the emulator so it's cheap to import and test.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Set, Tuple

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

# Score per first visit (owner-approved, #29/#30). Exploring Pallet Town and Route 1 (~400 tiles, 6 maps) is then
# worth about as much as receiving the starter Pokémon (~370 points of party score).
TILE_SCORE = 1.0
MAP_SCORE = 10.0


@dataclass
class ExplorationTracker:
    """Counts unique (map, x, y) tiles and unique maps, starting once the player first appears in their bedroom."""
    started: bool = False
    tiles: Set[Tuple[int, int, int]] = field(default_factory=set)
    maps: Set[int] = field(default_factory=set)

    def visit(self, map_id: int, x: int, y: int) -> None:
        if not self.started:
            if map_id != START_MAP_REDS_HOUSE_2F:
                return
            self.started = True
        self.tiles.add((map_id, x, y))
        self.maps.add(map_id)

    def visit_from_game(self, game) -> None:
        """Read the current map and position from a PyBoy instance's RAM and record the visit."""
        self.visit(game.get_memory_value(RAM_CUR_MAP), game.get_memory_value(RAM_X_COORD),
                   game.get_memory_value(RAM_Y_COORD))

    @property
    def score(self) -> float:
        return TILE_SCORE * len(self.tiles) + MAP_SCORE * len(self.maps)

    def save(self, path: Path) -> None:
        """Write to a temporary file first, so a crash mid-save can't leave a corrupt file."""
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"started": self.started, "tiles": sorted(self.tiles), "maps": sorted(self.maps)}, f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "ExplorationTracker":
        with open(path) as f:
            data = json.load(f)
        return cls(started=data["started"], tiles={tuple(t) for t in data["tiles"]}, maps=set(data["maps"]))
