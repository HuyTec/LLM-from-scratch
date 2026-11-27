"""Encode and decode text with a character vocabulary."""
import re
import json

class Tokenizer:
    def __init__(self, text: str, unk_token: str = "<unk>", level = "char") -> None:
        self.unk_token = unk_token
        self.stoi: dict[str, int] = {self.unk_token: 0}
        self.itos: dict[int, str] = {0: self.unk_token}
        self.level = level
        self.build_vocab(text)

    def split_tokens(self, text: str) -> list[str]:
        if self.level == "char":
            return list(text)
        elif self.level == "word":
            return re.findall(r"\w+|\s+|[^\w\s]", text)
        raise ValueError(f"Unsupported level: {self.level}")

    def build_vocab(self, text: str) -> None:
        tokens = self.split_tokens(text)
        unique_tokens = sorted(set(tokens))
        for token in unique_tokens:
            if token not in self.stoi:
                idx = len(self.stoi)
                self.stoi[token] = idx
                self.itos[idx] = token

    def encode(self, text: str) -> list[int]:
        tokens = self.split_tokens(text)
        unk_id = self.stoi[self.unk_token]
        return [self.stoi.get(token, unk_id) for token in tokens]

    def decode(self, ids: list[int]) -> str:
        tokens = [self.itos.get(i, self.unk_token) for i in ids]
        return "".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)