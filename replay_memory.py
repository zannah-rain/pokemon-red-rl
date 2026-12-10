from collections import namedtuple, deque
import random
from pathlib import Path
import torch

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward", "lstm_initial_hidden_state", "lstm_initial_cell_state"))
class ReplayMemory(object):

    def __init__(self, capacity, checkpoint_path: Path) -> None:
        self.memory = deque(maxlen=capacity)
        self.checkpoint_path = checkpoint_path

    def push(self, *args) -> None:
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size) -> Transition:
        # Now ensures sampled transitions are in observed order
        indices = random.sample(range(len(self.memory)), batch_size)
        return [self.memory[i] for i in sorted(indices)]
    
    def __getitem__(self, index: int) -> Transition:
        return self.memory[index]

    def __len__(self):
        return len(self.memory)

    def load_checkpoint(self):
        if self.checkpoint_path.exists():
            self.memory = torch.load(self.checkpoint_path, map_location="cpu")  # Replay memory always lives on the CPU
