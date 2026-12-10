import csv

import pytest

import benchmark
from benchmark import ProgressTracker, START_MAP_REDS_HOUSE_2F as BEDROOM


def test_nothing_counted_before_player_reaches_bedroom():
    t = ProgressTracker()
    t.update(decision=1, map_id=0, x=0, y=0, party=0)  # Intro: RAM reads as Pallet Town (0, 0)
    t.update(decision=2, map_id=0, x=5, y=3, party=3)  # Garbage party count during intro is ignored too
    assert not t.started
    assert t.tiles == set() and t.maps == set()
    assert t.first_party_decision is None


def test_counting_starts_in_bedroom_and_includes_later_maps():
    t = ProgressTracker()
    t.update(1, 0, 0, 0, 0)
    t.update(2, BEDROOM, 3, 6, 0)
    t.update(3, BEDROOM, 3, 6, 0)  # Same tile again: not double counted
    t.update(4, BEDROOM, 4, 6, 0)
    t.update(5, 0, 5, 6, 0)  # Pallet Town after the start: counted
    assert t.started
    assert t.tiles == {(BEDROOM, 3, 6), (BEDROOM, 4, 6), (0, 5, 6)}
    assert t.maps == {BEDROOM, 0}


def test_same_coordinates_on_different_maps_are_different_tiles():
    t = ProgressTracker()
    t.update(1, BEDROOM, 1, 1, 0)
    t.update(2, 37, 1, 1, 0)
    assert len(t.tiles) == 2


def test_first_party_decision_is_recorded_once():
    t = ProgressTracker()
    t.update(1, BEDROOM, 1, 1, 0)
    t.update(7, 40, 2, 2, 1)
    t.update(9, 40, 2, 3, 2)
    assert t.first_party_decision == 7


def _write_seed(path, finals):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=benchmark.CSV_FIELDS)
        w.writeheader()
        for decision, tiles, first in finals:
            w.writerow({k: 0 for k in benchmark.CSV_FIELDS} | {"decision": decision, "unique_tiles": tiles,
                                                                 "first_party_decision": first, "score": 1.5,
                                                                 "wall_seconds": 60})


def test_summary_table_aggregates_across_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    (tmp_path / "demo").mkdir()
    _write_seed(tmp_path / "demo" / "seed0.csv", [(500, 10, ""), (1000, 30, 800)])
    _write_seed(tmp_path / "demo" / "seed1.csv", [(500, 20, ""), (1000, 50, "")])
    table = benchmark.summarize_runs(["demo"])
    row = table.splitlines()[2]
    assert "| demo | 2 | 40 (30–50) |" in row
    assert "| 1/2 | 800 (800–800) |" in row
    assert "| 28 (20–35) |" in row  # Tiles AUC: seed0 mean 20, seed1 mean 35 -> 27.5, shown as 28


def test_summary_errors_when_run_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        benchmark.summarize_runs(["nope"])
