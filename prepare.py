"""Chuẩn bị dữ liệu, tokenizer và token IDs cho các thí nghiệm."""

import argparse
import json
import random
import tomllib
from pathlib import Path
from typing import Any

from tokenizer import Tokenizer


DEFAULT_RAW_PATH = Path("data/raw/input.txt")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_TOKENIZER_LEVEL = "char"
DEFAULT_UNKNOWN_TOKEN = "<unk>"
DEFAULT_VOCAB_SIZE = 5000
DEFAULT_LOG_EVERY = 25
DEFAULT_BPE_CHUNK_LENGTH: int | None = None
DEFAULT_SPLIT_MODE = "contiguous"
DEFAULT_BLOCK_SIZE = 8192
DEFAULT_SPLIT_SEED = 42


def prepare(
    raw_path: str | Path = DEFAULT_RAW_PATH,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    tokenizer_level: str = DEFAULT_TOKENIZER_LEVEL,
    unknown_token: str = DEFAULT_UNKNOWN_TOKEN,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    log_every: int = DEFAULT_LOG_EVERY,
    bpe_chunk_length: int | None = DEFAULT_BPE_CHUNK_LENGTH,
    split_mode: str = DEFAULT_SPLIT_MODE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """Chia dữ liệu, học tokenizer trên train và ghi đè toàn bộ artifact.

    Tất cả artifact được tạo lại ở mỗi lần gọi để các thí nghiệm không dùng
    nhầm token IDs hoặc vocabulary cũ.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction phải nằm trong khoảng (0, 1)")
    if split_mode not in {"contiguous", "blocks"}:
        raise ValueError("split_mode phải là 'contiguous' hoặc 'blocks'")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size phải là số nguyên dương")

    raw_path = Path(raw_path)
    processed_dir = Path(processed_dir)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy raw data: {raw_path}")

    text = raw_path.read_text(encoding="utf-8")
    if len(text) < 2:
        raise ValueError("Raw data phải có ít nhất 2 ký tự")

    split_index = int(len(text) * train_fraction)
    if split_index <= 0 or split_index >= len(text):
        raise ValueError("train_fraction làm cho tập train hoặc validation bị rỗng")

    if split_mode == "contiguous":
        train_text = text[:split_index]
        valid_text = text[split_index:]
        train_block_count = None
    else:
        blocks = [text[start : start + block_size] for start in range(0, len(text), block_size)]
        if len(blocks) < 2:
            raise ValueError("blocks split cần ít nhất hai block")
        indices = list(range(len(blocks)))
        random.Random(split_seed).shuffle(indices)
        train_block_count = max(1, min(len(blocks) - 1, int(len(blocks) * train_fraction)))
        train_indices = set(indices[:train_block_count])
        train_text = "".join(blocks[index] for index in indices if index in train_indices)
        valid_text = "".join(blocks[index] for index in indices if index not in train_indices)

    # Học vocabulary chỉ từ train để tránh validation leakage.
    tokenizer = Tokenizer(
        train_text,
        unk_token=unknown_token,
        level=tokenizer_level,
        vocab_size=vocab_size,
        log_every=log_every,
        chunk_length=bpe_chunk_length,
    )
    train_ids = tokenizer.encode(train_text)
    valid_ids = tokenizer.encode(valid_text)

    processed_dir.mkdir(parents=True, exist_ok=True)

    # mode="w" cố ý ghi đè artifact cũ.
    (processed_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (processed_dir / "validation.txt").write_text(valid_text, encoding="utf-8")
    tokenizer.save(processed_dir / "tokenizer.json")

    tokens_payload = {
        "raw_path": str(raw_path),
        "train_fraction": train_fraction,
        "split_index": split_index,
        "tokenizer_level": tokenizer_level,
        "unknown_token": unknown_token,
        "requested_vocab_size": vocab_size,
        "vocab_size": tokenizer.vocab_size,
        "bpe_chunk_length": bpe_chunk_length,
        "split_mode": split_mode,
        "block_size": block_size,
        "split_seed": split_seed,
        "train_block_count": train_block_count,
        "train_text_length": len(train_text),
        "validation_text_length": len(valid_text),
        "train_ids": train_ids,
        "validation_ids": valid_ids,
    }
    with (processed_dir / "tokens.json").open("w", encoding="utf-8") as file:
        json.dump(tokens_payload, file, ensure_ascii=False, separators=(",", ":"))

    summary = {
        "train_text_length": len(train_text),
        "validation_text_length": len(valid_text),
        "train_tokens": len(train_ids),
        "validation_tokens": len(valid_ids),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_path": str(processed_dir / "tokenizer.json"),
        "tokens_path": str(processed_dir / "tokens.json"),
    }
    print(
        f"Prepared | train={len(train_ids):,} tokens | "
        f"valid={len(valid_ids):,} tokens | vocab={tokenizer.vocab_size}"
    )
    print(f"Saved: {processed_dir / 'tokenizer.json'}")
    print(f"Saved: {processed_dir / 'tokens.json'}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    parser.add_argument("--tokenizer-level", default=DEFAULT_TOKENIZER_LEVEL)
    parser.add_argument("--unknown-token", default=DEFAULT_UNKNOWN_TOKEN)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--bpe-chunk-length", type=int, default=DEFAULT_BPE_CHUNK_LENGTH)
    parser.add_argument("--split-mode", choices=("contiguous", "blocks"), default=DEFAULT_SPLIT_MODE)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    args = parser.parse_args()
    if args.config is None:
        return args

    with args.config.open("rb") as file:
        config = tomllib.load(file)
    values = config.get("prepare", config)
    return argparse.Namespace(
        raw_path=Path(values.get("raw_path", DEFAULT_RAW_PATH)),
        processed_dir=Path(values.get("processed_dir", DEFAULT_PROCESSED_DIR)),
        train_fraction=values.get("train_fraction", DEFAULT_TRAIN_FRACTION),
        tokenizer_level=values.get("tokenizer_level", DEFAULT_TOKENIZER_LEVEL),
        unknown_token=values.get("unknown_token", DEFAULT_UNKNOWN_TOKEN),
        vocab_size=values.get("vocab_size", DEFAULT_VOCAB_SIZE),
        log_every=values.get("log_every", DEFAULT_LOG_EVERY),
        bpe_chunk_length=values.get("bpe_chunk_length", DEFAULT_BPE_CHUNK_LENGTH),
        split_mode=values.get("split_mode", DEFAULT_SPLIT_MODE),
        block_size=values.get("block_size", DEFAULT_BLOCK_SIZE),
        split_seed=values.get("split_seed", DEFAULT_SPLIT_SEED),
    )


if __name__ == "__main__":
    prepare(**vars(_parse_args()))
