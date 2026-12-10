"""Issue #3: action selection must prefer higher values whatever their sign/scale, and sample only once."""
import pytest
import torch

import pokered
from conftest import random_network_state
from player import action_probabilities, sample_action

Q_VECTORS = {
    "all_negative": [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
    "all_positive": [8.0, 1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0],
    "mixed": [-0.5, 2.0, 0.0, -3.0, 1.0, 0.25, -1.0, 4.0],
    "near_zero": [1e-4, -2e-4, 3e-4, 0.0, -1e-4, 2e-4, -3e-4, 4e-4],
}


@pytest.mark.parametrize("name", Q_VECTORS)
@pytest.mark.parametrize("temperature", [0.1, 1.0, 5.0])
def test_higher_value_always_gets_higher_probability(name, temperature):
    q = torch.tensor([Q_VECTORS[name]])
    p = action_probabilities(q, temperature)[0]
    order = torch.argsort(q[0])
    assert torch.all(p[order][1:] > p[order][:-1]), f"probabilities not increasing with Q for {name}"
    assert torch.isclose(p.sum(), torch.tensor(1.0))


@pytest.mark.parametrize("scale", [0.01, 3.0, 100.0])
@pytest.mark.parametrize("shift", [-50.0, 7.0])
def test_probabilities_unchanged_by_scaling_and_shifting(scale, shift):
    q = torch.tensor([Q_VECTORS["mixed"]])
    # 1e-4 tolerance: float32 rounding of q * 0.01 + 7 alone shifts the standardised values by ~3e-5
    assert torch.allclose(action_probabilities(q, 1.0), action_probabilities(q * scale + shift, 1.0), atol=1e-4)


def test_equal_values_give_uniform_distribution():
    p = action_probabilities(torch.full((1, 8), 3.7), 1.0)
    assert not torch.isnan(p).any()
    assert torch.allclose(p, torch.full((1, 8), 1 / 8))


def test_sampled_frequencies_match_probabilities():
    # A single sampling step: frequencies over many samples should match the computed probabilities
    torch.manual_seed(0)
    q = torch.tensor([Q_VECTORS["mixed"]])
    p = action_probabilities(q, 1.0)[0]
    samples = torch.cat([sample_action(q, 1.0) for _ in range(20_000)]).flatten()
    freq = torch.bincount(samples, minlength=8).float() / samples.numel()
    assert (freq - p).abs().max() < 0.01


def test_select_action_uses_the_new_sampling(make_player):
    # Near-zero temperature: the sampling path should (almost) always pick the network's best action
    torch.manual_seed(0)
    player = make_player()
    state = random_network_state(batch=1)
    picks = [player.select_action(state, temperature=1e-3)[3].item() for _ in range(20)]
    assert all(picks)


def test_temperature_schedule_anneals_to_0_1():
    assert pokered.EPS_START == 1 and pokered.EPS_END == 0.1
