import sys
from pathlib import Path

import pytest

# Make the project's top-level modules importable from tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def make_player(tmp_path):
    """Build a Player exactly as pokered.py configures it, with checkpoint paths inside tmp_path."""
    import torch
    import pokered

    def _make(seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        config = pokered.RunConfig(checkpoint_dir=tmp_path, memory_path=tmp_path / "memory.pkl",
                                   game_state_path=tmp_path / "game.pkl", device=device)
        return pokered.create_player(config)

    return _make


def random_network_state(batch: int, seed: int = 0, device: str = "cpu"):
    """A batch of random screens (tile IDs) and linear features, with zero LSTM state."""
    import torch
    from player_network import InternalNetworkState, NetworkState
    g = torch.Generator().manual_seed(seed)
    screens = torch.randint(0, 384, (batch, 1, 18, 20), generator=g).to(device)
    linear = torch.randn(batch, 13, generator=g).to(device)
    hidden = InternalNetworkState(torch.zeros(1, batch, 512, device=device), torch.zeros(1, batch, 512, device=device))
    return NetworkState(state=(screens, linear), internal_network_state=hidden)


def available_devices():
    import torch
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def fill_memory(player, n: int, seed: int = 0):
    """Push n random transitions shaped like the ones pokered.py stores."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)

    def state(action):
        return (torch.randint(0, 384, (1, 1, 18, 20), generator=g),
                torch.cat([torch.zeros(1, 5), F.one_hot(action.view(1), 8).float()], dim=1))

    for _ in range(n):
        action = torch.randint(0, 8, (1, 1), generator=g)
        player.memory.push(state(action), action, state(action), torch.randn(1, 1, generator=g),
                           torch.zeros(1, 1, 512), torch.zeros(1, 1, 512))
