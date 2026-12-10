"""Issue #7: the target network must run in eval mode, so its outputs are deterministic."""
import torch

from conftest import random_network_state


def test_target_network_in_eval_mode_after_creation(make_player):
    assert make_player().target_network.training is False


def test_target_network_stays_in_eval_mode_after_load_and_soft_update(make_player):
    player = make_player()
    player.save_checkpoint()
    reloaded = make_player(seed=1)
    reloaded.load_checkpoint()
    assert reloaded.target_network.training is False
    reloaded.update_target_network(tau=0.05)
    assert reloaded.target_network.training is False


def test_target_network_gives_identical_outputs_for_identical_input(make_player):
    player = make_player()
    state = random_network_state(batch=4)
    with torch.no_grad():
        a, _, hidden_a = player.target_network(state)
        b, _, hidden_b = player.target_network(state)
    assert torch.equal(a.total_score_prediction, b.total_score_prediction)
    assert torch.equal(hidden_a.lstm_hidden_state, hidden_b.lstm_hidden_state)


def test_player_network_still_trains_with_dropout(make_player):
    # Only the target network should be in eval mode
    assert make_player().player_network.training is True
