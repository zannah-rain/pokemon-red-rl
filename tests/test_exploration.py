"""Exploration reward (issues #29, #30): unique tiles and maps visited, as part of the game score."""
import benchmark
import calculate_score
import exploration
from exploration import (MAP_SCORE, RAM_CUR_MAP, RAM_X_COORD, RAM_Y_COORD, START_MAP_REDS_HOUSE_2F as BEDROOM,
                         TILE_SCORE, ExplorationTracker)

PALLET = 0


class FakeGame:
    """Just enough of PyBoy for the trackers: RAM reads of map and position."""

    def __init__(self):
        self.ram = {RAM_CUR_MAP: 0, RAM_X_COORD: 0, RAM_Y_COORD: 0}

    def at(self, map_id, x, y):
        self.ram.update({RAM_CUR_MAP: map_id, RAM_X_COORD: x, RAM_Y_COORD: y})
        return self

    def get_memory_value(self, address):
        return self.ram[address]


class FakePokedex:
    def get_number_pokemon_caught(self):
        return 0

    def get_number_pokemon_seen(self):
        return 0


class FakeWrapper:
    def get_pokedex(self):
        return FakePokedex()


class FakePlayer:
    money = 0
    num_badges = 0
    num_pokemon_in_party = 0


def test_weights_are_the_approved_values():
    assert TILE_SCORE == 1.0 and MAP_SCORE == 10.0


def test_tiles_count_once_and_maps_are_distinct():
    t = ExplorationTracker()
    t.visit(BEDROOM, 3, 6)
    t.visit(BEDROOM, 3, 6)
    t.visit(BEDROOM, 4, 6)
    t.visit(PALLET, 3, 6)  # Same coordinates on another map: a different tile
    assert t.tiles == {(BEDROOM, 3, 6), (BEDROOM, 4, 6), (PALLET, 3, 6)}
    assert t.maps == {BEDROOM, PALLET}
    assert t.score == 3 * TILE_SCORE + 2 * MAP_SCORE


def test_nothing_counted_before_the_bedroom():
    t = ExplorationTracker()
    t.visit(PALLET, 0, 0)  # Title screen reads as Pallet Town (0, 0)
    t.visit(PALLET, 5, 5)
    assert not t.started and t.tiles == set() and t.maps == set() and t.score == 0


def test_score_rewards_first_visits_only():
    """Reward is the change in score between decisions: +1 for a new tile, +10 more for a new map, 0 for revisits."""
    tracker = calculate_score.ScoreTracker()
    game, player, wrapper = FakeGame(), FakePlayer(), FakeWrapper()

    def reward_after(map_id, x, y, previous):
        score = tracker.calculate_score(player, wrapper, game.at(map_id, x, y))
        return score - previous, score

    score = tracker.calculate_score(player, wrapper, game.at(PALLET, 0, 0))  # Title screen
    assert score == 0
    r, score = reward_after(BEDROOM, 3, 6, score)
    assert r == TILE_SCORE + MAP_SCORE  # First tile of the first map
    r, score = reward_after(BEDROOM, 3, 6, score)
    assert r == 0  # Standing still
    r, score = reward_after(BEDROOM, 4, 6, score)
    assert r == TILE_SCORE  # New tile, known map
    r, score = reward_after(BEDROOM, 3, 6, score)
    assert r == 0  # Revisit
    r, score = reward_after(PALLET, 5, 5, score)
    assert r == TILE_SCORE + MAP_SCORE  # New map


def test_save_and_load_round_trip(tmp_path):
    t = ExplorationTracker()
    for tile in [(BEDROOM, 3, 6), (BEDROOM, 4, 6), (PALLET, 5, 5)]:
        t.visit(*tile)
    path = tmp_path / "exploration.json"
    t.save(path)
    loaded = ExplorationTracker.load(path)
    assert loaded == t
    assert not (tmp_path / "exploration.json.tmp").exists()
    # A resumed tracker doesn't pay again for known tiles
    before = loaded.score
    loaded.visit(BEDROOM, 3, 6)
    assert loaded.score == before


def test_score_trackers_are_independent():
    """No shared module-level state: two runs in one process don't see each other's visits."""
    a, b = calculate_score.ScoreTracker(), calculate_score.ScoreTracker()
    a.calculate_score(FakePlayer(), FakeWrapper(), FakeGame().at(BEDROOM, 3, 6))
    assert b.exploration.tiles == set()
    assert not hasattr(calculate_score, "score_tracker")


def test_benchmark_measures_with_the_reward_tracker_class():
    assert issubclass(benchmark.ProgressTracker, exploration.ExplorationTracker)
    assert benchmark.START_MAP_REDS_HOUSE_2F == BEDROOM
    reward_side, bench_side = ExplorationTracker(), benchmark.ProgressTracker()
    path = [(PALLET, 0, 0), (BEDROOM, 3, 6), (BEDROOM, 4, 6), (BEDROOM, 4, 6), (PALLET, 5, 5), (12, 5, 5)]
    for i, (m, x, y) in enumerate(path):
        reward_side.visit(m, x, y)
        bench_side.update(i, m, x, y, party=0)
    assert bench_side.tiles == reward_side.tiles and bench_side.maps == reward_side.maps
