"""Issue #4: train small batches often; future rewards switch on after a number of samples trained."""
import json

import pokered
from conftest import fill_memory
from pokered import BATCH_SIZE, LEARNING_STARTS, TRAIN_EVERY, should_train


def simulate_training_steps(decisions: int) -> int:
    """Training steps taken by the end of `decisions` decisions, following pokered.run's bookkeeping:
    decision d has pushed d - 1 transitions (the first decision has no previous one) when training is checked."""
    return sum(should_train(d, d - 1) for d in range(1, decisions + 1))


def test_schedule_constants():
    assert (BATCH_SIZE, TRAIN_EVERY, LEARNING_STARTS) == (64, 16, 1024)
    assert pokered.GAMMA_ACTIVATION_SAMPLES == 51_200


def test_no_training_before_learning_starts():
    assert not should_train(TRAIN_EVERY * 10, LEARNING_STARTS - 1)
    assert should_train(TRAIN_EVERY * 10, LEARNING_STARTS)


def test_trains_only_every_train_every_decisions():
    assert [d for d in range(2000, 2040) if should_train(d, 5000)] == [2000, 2016, 2032]


def test_first_training_step_and_counts_in_a_run():
    first = next(d for d in range(1, 5000) if should_train(d, d - 1))
    assert first == 1040  # First multiple of 16 with at least 1,024 stored transitions
    assert simulate_training_steps(20_000) == (20_000 - 1040) // 16 + 1  # 1,186 steps in a benchmark run


def test_future_rewards_switch_on_after_the_sample_threshold(make_player, capsys):
    player = make_player()
    player.gamma_activation_samples = 64
    fill_memory(player, 40)
    player.train(batch_size=32)  # 32 samples trained: still below 64
    assert "Gamma not yet activated" in capsys.readouterr().out
    player.train(batch_size=32)  # 64 samples: active
    assert "Gamma not yet activated" not in capsys.readouterr().out
    assert player.samples_trained == 64 and player.epoch == 2


def test_checkpoint_info_round_trip(make_player, tmp_path):
    player = make_player()
    player.epoch, player.samples_trained, player.gamma_activation_samples = 7, 448, 3200
    player.save_checkpoint()
    reloaded = make_player()
    reloaded.load_checkpoint()
    assert (reloaded.epoch, reloaded.samples_trained, reloaded.gamma_activation_samples) == (7, 448, 3200)


def test_old_checkpoint_info_is_converted_to_samples(make_player, tmp_path):
    (tmp_path / pokered.PLAYER_JSON_INFO_FILENAME).write_text(json.dumps({"epoch": 245, "gamma_activation_epoch": 50}))
    player = make_player()
    player.load_checkpoint()
    assert player.samples_trained == 245 * 1024
    assert player.gamma_activation_samples == 50 * 1024
