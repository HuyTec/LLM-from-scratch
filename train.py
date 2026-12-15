"""Khởi tạo và huấn luyện GPT bằng tham số truyền từ notebook/config."""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluate import evaluate
from model import GPT, embedding_layer, position_embedding_layer


def initialize(
    vocab_size: int,
    context_length: int,
    embedding_dim: int,
    num_blocks: int,
    num_attention_head: int,
    num_head_dim: int,
    expansion_coef: int,
    num_hidden_layers: int = 1,
    layer_norm_epsilon: float = 1e-5,
    device: str | torch.device = "cpu",
    seed: int = 42,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.0,
    optimizer_betas: tuple[float, float] = (0.9, 0.999),
    optimizer_epsilon: float = 1e-8,
    bias: bool = True,
) -> tuple[GPT, torch.nn.Embedding, torch.nn.Embedding, torch.optim.AdamW]:
    """Tạo mô hình mới; optimizer quản lý cả hai embedding và GPT."""
    torch.manual_seed(seed)
    token_embedding = embedding_layer(vocab_size, embedding_dim).to(device)
    position_embedding = position_embedding_layer(context_length, embedding_dim).to(device)
    gpt = GPT(
        num_blocks=num_blocks,
        embedding_dim=embedding_dim,
        num_attention_head=num_attention_head,
        num_head_dim=num_head_dim,
        expansion_coef=expansion_coef,
        vocab_size=vocab_size,
        num_hidden_layers=num_hidden_layers,
        layer_norm_epsilon=layer_norm_epsilon,
        bias=bias,
        max_seq_len=context_length,
    ).to(device)
    parameters = (
        list(token_embedding.parameters())
        + list(position_embedding.parameters())
        + list(gpt.parameters())
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=optimizer_betas,
        eps=optimizer_epsilon,
    )
    return gpt, token_embedding, position_embedding, optimizer


def train(
    gpt: GPT,
    token_embedding: torch.nn.Embedding,
    position_embedding: torch.nn.Embedding,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: str | torch.device,
    max_steps: int,
    eval_every: int,
    log_every: int,
    checkpoint_path: str | Path,
    model_config: dict,
) -> dict:
    """Học đúng max_steps; hết loader thì sang epoch mới, lưu validation tốt nhất.

    model_config chứa tham số dựng lại mô hình, không quy định format file config.
    Train loss ghi log là trung bình theo token kể từ lần log trước.
    """
    for name, value in (
        ("max_steps", max_steps), ("eval_every", eval_every), ("log_every", log_every)
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} phải là số nguyên dương")
    if len(train_loader) == 0 or len(valid_loader) == 0:
        raise ValueError("Train loader và validation loader phải có ít nhất một batch")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for module in (token_embedding, position_embedding, gpt):
        module.train()
    global_step = 0
    epoch = 0
    best_validation_loss = float("inf")
    train_history = []
    validation_history = []
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0

    while global_step < max_steps:
        epoch += 1
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            position_ids = torch.arange(x_batch.shape[1], device=device)
            optimizer.zero_grad(set_to_none=True)
            X = token_embedding(x_batch) + position_embedding(position_ids)
            logits = gpt(X)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y_batch.reshape(-1),
            )
            loss.backward()
            optimizer.step()
            global_step += 1
            total_loss += loss.detach().double() * y_batch.numel()
            total_tokens += y_batch.numel()

            if global_step % log_every == 0 or global_step == max_steps:
                train_loss = (total_loss / total_tokens).item()
                if not math.isfinite(train_loss):
                    raise FloatingPointError("Train loss không hữu hạn")
                train_history.append({
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": train_loss,
                })
                print(f"Bước {global_step} | train loss: {train_loss:.4f}", flush=True)
                total_loss.zero_()
                total_tokens = 0

            if global_step % eval_every == 0 or global_step == max_steps:
                validation_loss = evaluate(
                    gpt, token_embedding, position_embedding, valid_loader, device
                )
                if not math.isfinite(validation_loss):
                    raise FloatingPointError("Validation loss không hữu hạn")
                validation_history.append({
                    "step": global_step,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                })
                print(f"Bước {global_step} | validation loss: {validation_loss:.4f}", flush=True)
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    torch.save({
                        "step": global_step,
                        "epoch": epoch,
                        "validation_loss": validation_loss,
                        "token_embedding": token_embedding.state_dict(),
                        "position_embedding": position_embedding.state_dict(),
                        "gpt": gpt.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": {**model_config, "bias": gpt.lm_head.bias is not None},
                    }, checkpoint_path)
                    print("Đã lưu checkpoint tốt nhất.", flush=True)

            if global_step >= max_steps:
                break

    return {
        "global_step": global_step,
        "epochs_started": epoch,
        "best_validation_loss": best_validation_loss,
        "train_history": train_history,
        "validation_history": validation_history,
    }
