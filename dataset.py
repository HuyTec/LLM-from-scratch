"""Create next-token examples from one split at a time."""

# TODO: Slice context + 1 token IDs and shift the targets by one token.
import torch
from collections.abc import Sequence
from torch.utils.data import DataLoader

class Dataset:
    def __init__(self, ids: Sequence[int], context_length: int, stride: int = 1) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be greater than 0")
        if stride <= 0:
            raise ValueError("stride must be greater than 0")
        self.ids = ids
        self.context_length = context_length
        self.stride = stride

    def __len__(self) -> int:
        return max(0, (len(self.ids) - self.context_length - 1) // self.stride + 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of range")
        start = idx * self.stride
        x = self.ids[start : start + self.context_length]
        y = self.ids[start + 1 : start + self.context_length + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
    
    def create_dataloader(self, batch_size: int = 1, shuffle: bool = False) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)
