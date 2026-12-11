"""Issues #9 (reward scaling) and #8 (uncertainty target scaling)."""
import math

import torch

from player import abs_error_target, scale_reward


def test_zero_reward_stays_zero():
    assert scale_reward(torch.zeros(5)).eq(0).all()


def test_scale_is_monotonic_and_keeps_sign():
    r = torch.tensor([-370.0, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 370.0])
    s = scale_reward(r)
    assert torch.all(s[1:] > s[:-1])
    assert torch.equal(torch.sign(s), torch.sign(r))


def test_known_values():
    for r, expected in [(1.0, math.log(2)), (10.0, math.log(11)), (370.0, math.log(371))]:
        assert abs(scale_reward(torch.tensor([r])).item() - expected) < 1e-6


def test_reward_target_does_not_depend_on_the_rest_of_the_batch():
    """Per-batch standardisation (the old code) gave the same reward different targets in different batches."""
    alone = scale_reward(torch.tensor([[1.0], [0.0], [0.0]]))
    with_spike = scale_reward(torch.tensor([[1.0], [0.0], [370.0]]))
    assert alone[0].item() == with_spike[0].item()
    assert alone[1].item() == with_spike[1].item() == 0.0


def test_constant_error_settles_at_the_error_not_100x():
    gamma, e = 0.99, torch.tensor([2.0])
    estimate = torch.tensor([0.0])
    for _ in range(5000):  # Repeatedly bootstrap from the previous estimate, as training does
        estimate = abs_error_target(e, estimate, gamma, future_active=True)
    assert abs(estimate.item() - 2.0) < 1e-3  # The old formula, e + gamma * e', settles at e / (1 - gamma) = 200


def test_no_bootstrap_before_future_rewards_switch_on():
    e, next_e = torch.tensor([2.0, 3.0]), torch.tensor([50.0, 60.0])
    assert torch.equal(abs_error_target(e, next_e, 0.99, future_active=False), e)
    after = abs_error_target(e, next_e, 0.99, future_active=True)
    assert torch.allclose(after, 0.01 * e + 0.99 * next_e)
