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
        # SỬA ĐỔI: chuyển IDs sang tensor một lần. Trước đây __getitem__
        # tạo torch.tensor() mới cho từng cửa sổ, gây copy lặp lại mỗi epoch.
        self.ids = torch.as_tensor(ids, dtype=torch.long)
        if self.ids.ndim != 1:
            raise ValueError("ids phải là một dãy một chiều")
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
        return x, y
    
    def create_dataloader(
        self,
        batch_size: int = 1,
        shuffle: bool = False,
        debug: bool = False,
    ) -> DataLoader:
        """Tạo DataLoader; debug chỉ in một dòng tổng quan, không log từng mẫu."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size phải là số nguyên dương")
        if debug:
            print(
                f"Dataset | samples={len(self):,} | batches="
                f"{(len(self) + batch_size - 1) // batch_size:,} | "
                f"batch_size={batch_size} | shuffle={shuffle}"
            )
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)
