"""Issue #2: a sample's outputs must not depend on the other samples in its batch."""
import torch

from conftest import random_network_state
from player_network import InternalNetworkState, NetworkState


def test_row_gives_same_outputs_alone_and_in_a_batch(make_player):
    net = make_player().player_network.eval()
    batch = random_network_state(batch=8)
    alone = NetworkState(state=(batch.state[0][:1], batch.state[1][:1]),
                         internal_network_state=InternalNetworkState(torch.zeros(1, 1, 512), torch.zeros(1, 1, 512)))
    with torch.no_grad():
        batch_out, _, batch_hidden = net(batch)
        alone_out, _, alone_hidden = net(alone)
    assert torch.allclose(alone_out.total_score_prediction, batch_out.total_score_prediction[:1], atol=1e-5)
    for a, b in zip(alone_out.outputs_list + alone_out.outputs_abs_error_estimation_list,
                    batch_out.outputs_list + batch_out.outputs_abs_error_estimation_list):
        assert torch.allclose(a, b[:1], atol=1e-5)
    assert torch.allclose(alone_hidden.lstm_hidden_state, batch_hidden.lstm_hidden_state[:, :1], atol=1e-5)
