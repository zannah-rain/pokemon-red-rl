"""Issue #11: everything works on CPU and (when available) CUDA; replay memory always stays on the CPU."""
import pytest
import torch

import pokered
from conftest import available_devices, fill_memory, random_network_state


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param not in available_devices():
        pytest.skip("CUDA not available")
    return request.param


def test_networks_on_requested_device(make_player, device):
    player = make_player(device=device)
    for net in (player.player_network, player.target_network):
        assert {p.device.type for p in net.parameters()} == {device}


def test_forward_and_select_action(make_player, device):
    player = make_player(device=device)
    action, _, hidden, _, outputs = player.select_action(random_network_state(1, device=device), temperature=1.0)
    assert action.device.type == device and outputs.total_score_prediction.device.type == device
    assert hidden.lstm_hidden_state.device.type == device


def test_training_step_keeps_memory_on_cpu(make_player, device):
    player = make_player(device=device)
    fill_memory(player, 40)  # pushed as CPU tensors, as pokered.run does
    losses, _, _, _, _ = player.train(batch_size=32)
    assert all(torch.isfinite(l).all() for l in losses)
    stored = player.memory[0]
    assert stored.state[0].device.type == "cpu" and stored.lstm_initial_hidden_state.device.type == "cpu"


@pytest.mark.parametrize("save_on", ["cpu", "cuda"])
@pytest.mark.parametrize("load_on", ["cpu", "cuda"])
def test_checkpoints_load_across_devices(make_player, save_on, load_on):
    for d in (save_on, load_on):
        if d not in available_devices():
            pytest.skip("CUDA not available")
    saved = make_player(device=save_on)
    saved.save_checkpoint()
    loaded = make_player(seed=1, device=load_on)
    loaded.load_checkpoint()
    for a, b in zip(saved.player_network.parameters(), loaded.player_network.parameters()):
        assert b.device.type == load_on and torch.equal(a.cpu(), b.cpu())


def test_to_cpu_state_moves_both_parts():
    s = pokered.state_data(screen_data=torch.zeros(1, 1, 18, 20, dtype=torch.int), state_linear_features=torch.zeros(1, 13))
    moved = pokered.to_cpu_state(s)
    assert moved.screen_data.device.type == "cpu" and moved.state_linear_features.device.type == "cpu"


def test_resolve_device():
    assert pokered.resolve_device("cpu") == torch.device("cpu")
    assert pokered.resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
