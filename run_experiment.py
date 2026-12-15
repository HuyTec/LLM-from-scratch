"""Chạy một thí nghiệm GPT trực tiếp từ config TOML."""

import argparse
import json
import tomllib
from pathlib import Path

import torch

from dataset import Dataset
from generate import generate_greedy
from tokenizer import Tokenizer
from train import initialize, train


def load_config(path: str | Path) -> dict:
    """Đọc config TOML của một thí nghiệm."""
    with Path(path).open("rb") as file:
        return tomllib.load(file)


def run(config_path: str | Path, processed_dir: str | Path) -> dict:
    """Nạp artifact dùng chung, train model và lưu kết quả của thí nghiệm."""
    config_path = Path(config_path)
    config = load_config(config_path)
    processed_dir = Path(processed_dir)

    tokens_path = processed_dir / "tokens.json"
    tokenizer_path = processed_dir / "tokenizer.json"
    if not tokens_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Thiếu artifact trong {processed_dir}. "
            "Hãy chạy prepare.py trước."
        )

    with tokens_path.open("r", encoding="utf-8") as file:
        tokens_payload = json.load(file)

    tokenizer = Tokenizer(
        "",
        level=tokens_payload["tokenizer_level"],
        unk_token=tokens_payload["unknown_token"],
        log_every=0,
    )
    tokenizer.load(tokenizer_path)

    dataset_config = config["dataset"]
    train_dataset = Dataset(
        tokens_payload["train_ids"],
        dataset_config["context_length"],
        stride=dataset_config["train_stride"],
    )
    valid_dataset = Dataset(
        tokens_payload["validation_ids"],
        dataset_config["context_length"],
        stride=dataset_config["validation_stride"],
    )
    train_loader = train_dataset.create_dataloader(
        dataset_config["batch_size"],
        shuffle=dataset_config["shuffle_train"],
        debug=True,
    )
    valid_loader = valid_dataset.create_dataloader(
        dataset_config["batch_size"],
        shuffle=dataset_config["shuffle_validation"],
        debug=True,
    )

    training_config = config["training"]
    requested_device = training_config.get("device", "cpu")
    device = requested_device
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA không khả dụng; chuyển sang CPU.", flush=True)
        device = "cpu"

    model_config = config["model"]
    gpt, token_embedding, position_embedding, optimizer = initialize(
        vocab_size=tokenizer.vocab_size,
        context_length=dataset_config["context_length"],
        embedding_dim=model_config["embedding_dim"],
        num_blocks=model_config["num_blocks"],
        num_attention_head=model_config["num_attention_heads"],
        num_head_dim=model_config["num_head_dim"],
        expansion_coef=model_config["expansion_coef"],
        num_hidden_layers=model_config["num_hidden_layers"],
        layer_norm_epsilon=model_config["layer_norm_epsilon"],
        device=device,
        seed=config.get("seed", 42),
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        optimizer_betas=tuple(training_config["optimizer_betas"]),
        optimizer_epsilon=training_config["optimizer_epsilon"],
        bias=model_config["bias"],
    )

    output_config = config["output"]
    run_dir = Path(output_config["run_root"]) / output_config["experiment_name"]
    checkpoint_path = run_dir / output_config["checkpoint_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    if "max_epochs" in training_config:
        max_epochs = training_config["max_epochs"]
        if type(max_epochs) is not int or max_epochs <= 0:
            raise ValueError("max_epochs phải là số nguyên dương")
        max_steps = len(train_loader) * max_epochs
        print(
            f"Training limit: {max_epochs} epochs | "
            f"{len(train_loader)} batches/epoch | {max_steps} steps",
            flush=True,
        )
    else:
        max_steps = training_config["max_steps"]

    history = train(
        gpt=gpt,
        token_embedding=token_embedding,
        position_embedding=position_embedding,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        max_steps=max_steps,
        eval_every=training_config["eval_every"],
        log_every=training_config["log_every"],
        checkpoint_path=checkpoint_path,
        model_config={
            "context_length": dataset_config["context_length"],
            "embedding_dim": model_config["embedding_dim"],
            "num_blocks": model_config["num_blocks"],
            "num_attention_head": model_config["num_attention_heads"],
            "num_head_dim": model_config["num_head_dim"],
            "expansion_coef": model_config["expansion_coef"],
            "num_hidden_layers": model_config["num_hidden_layers"],
            "layer_norm_epsilon": model_config["layer_norm_epsilon"],
            "vocab_size": tokenizer.vocab_size,
        },
    )

    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    generation_config = config["generation"]
    generated = generate_greedy(
        prompt=generation_config["prompt"],
        tokenizer=tokenizer,
        gpt=gpt,
        token_embedding=token_embedding,
        position_embedding=position_embedding,
        context_length=dataset_config["context_length"],
        max_new_tokens=generation_config["max_new_tokens"],
        temperature=generation_config["temperature"],
        device=device,
        debug=generation_config["debug"],
    )
    (run_dir / "generated.txt").write_text(generated, encoding="utf-8")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {run_dir / 'history.json'}")
    print(f"Generated: {run_dir / 'generated.txt'}")
    return history


def main() -> None:
    # Giữ help ASCII để PowerShell dùng code page cp1252 không lỗi Unicode.
    parser = argparse.ArgumentParser(description="Run one GPT experiment from TOML.")
    parser.add_argument("--config", required=True, help="Experiment TOML config")
    parser.add_argument(
        "--processed-dir",
        default="data/processed/char",
        help="Shared artifact directory (default: data/processed/char)",
    )
    args = parser.parse_args()
    run(args.config, args.processed_dir)


if __name__ == "__main__":
    main()
