"""Issue #1: the image encoder must only see tiles through their embedding, not as raw ID numbers."""
import torch

from conftest import random_network_state


def test_encoder_is_invariant_to_relabelling_tiles(make_player):
    # Tile IDs are just names. Renumbering every tile and reordering the embedding table to match must not
    # change the encoder output.
    net = make_player().player_network.eval()
    relabelled = make_player().player_network.eval()
    relabelled.load_state_dict(net.state_dict())
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(384, generator=g)  # old ID i becomes new ID perm[i]
    with torch.no_grad():
        relabelled.tile_embedding_net.weight[perm] = net.tile_embedding_net.weight
    screens = random_network_state(batch=3).state[0]
    with torch.no_grad():
        original, _ = net.encode_image(screens)
        renamed, _ = relabelled.encode_image(perm[screens])
    assert torch.allclose(original, renamed, atol=1e-5)


def test_first_residual_is_on_the_scale_of_the_features(make_player):
    net = make_player().player_network.eval()
    captured = {}
    net.conv_1_norm.register_forward_hook(lambda module, inputs, output: captured.setdefault("in", inputs[0]))
    with torch.no_grad():
        net.encode_image(random_network_state(batch=2).state[0])
    # Before the fix this was ~199 (the mean raw tile ID)
    assert captured["in"].abs().mean() < 10
