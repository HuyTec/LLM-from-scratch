"""Đánh giá next-token loss trên validation, không cập nhật trọng số."""

import torch
from torch.utils.data import DataLoader

from model import GPT


def evaluate(gpt: GPT,token_embedding: torch.nn.Embedding,  position_embedding: torch.nn.Embedding, valid_loader: DataLoader, device: str | torch.device,
) -> float:
    """Lấy tổng cross-entropy chia số token, rồi khôi phục chế độ ban đầu."""
    modules = (token_embedding, position_embedding, gpt)
    modes = [(child, child.training) for module in modules for child in module.modules()]
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0

    try:
        for module in modules:
            module.eval()
        with torch.no_grad():
            for x_batch, y_batch in valid_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                position_ids = torch.arange(x_batch.shape[1], device=device)
                X = token_embedding(x_batch) + position_embedding(position_ids)
                logits = gpt(X)
                batch_loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y_batch.reshape(-1),
                    reduction="sum",
                )
                # Chỉ chuyển tổng loss về Python một lần ở cuối.
                total_loss += batch_loss.double()
                total_tokens += y_batch.numel()

        if total_tokens == 0:
            raise ValueError("Validation loader không có token để đánh giá")
        return (total_loss / total_tokens).item()
    finally:
        for module, was_training in modes:
            module.train(was_training)
