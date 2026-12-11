import pytest
import torch

import pokered


@pytest.fixture
def restore_torch_flags():
    saved = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    yield
    torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[2], saved[3]


def test_cpu_leaves_flags_alone(restore_torch_flags):
    torch.use_deterministic_algorithms(False)
    pokered.configure_determinism(torch.device("cpu"))
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_enables_deterministic_mode_with_warnings(restore_torch_flags, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    pokered.configure_determinism(torch.device("cuda"))
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()  # Bilinear upsample backward has no deterministic CUDA kernel
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert __import__("os").environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
