"""Regression check run on every fix branch: one full training step on synthetic replay data."""
import torch

from conftest import fill_memory


def test_one_training_step_gives_finite_losses(make_player):
    player = make_player()
    fill_memory(player, 40)
    before = [p.detach().clone() for p in player.player_network.parameters()]

    first_order, error_estimation, understanding, osmd, odmd = player.train(batch_size=32)
    player.update_target_network(tau=0.05)

    for loss in list(first_order) + list(error_estimation) + [understanding]:
        assert torch.isfinite(loss).all()
    assert all(map(lambda v: v == v, [osmd, odmd]))  # not NaN
    changed = any(not torch.equal(b, p) for b, p in zip(before, player.player_network.parameters()))
    assert changed, "the optimizer step should change the network's parameters"
