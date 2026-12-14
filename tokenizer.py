"""Mã hóa và giải mã văn bản theo ký tự, từ, byte hoặc BPE trên ký tự."""
from collections import Counter
import re
import json


def _bpe_chunks(text: str) -> list[str]:
    """Giữ khoảng trắng và dấu câu; không gộp qua ranh giới các khối.
    \w+: Một hoặc nhiều ký tự chữ/số/gạch dưới liền nhau (ví dụ: "Large", "Language", "Model", "123").
    \s+: Một hoặc nhiều ký tự khoảng trắng liên tiếp (dấu cách ' ', tab \t, xuống dòng \n).
    [^\w\s]: Từng ký tự còn lại không phải chữ/số và cũng không phải khoảng trắng là dấu câu hoặc ký hiệu (ví dụ: ',', '.', '!', '?'), 
    mỗi ký tự tách riêng thành 1 phần tử.
    """
    return re.findall(r"\w+|\s+|[^\w\s]", text)


# def _merge_pair(tokens: list[str], pair: tuple[str, str]) -> list[str]:
#     """Gộp các lần xuất hiện không chồng lấn của một cặp, từ trái sang phải."""
#     updated = []
#     i = 0
#     while i < len(tokens):
#         if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
#             updated.append(pair[0] + pair[1])
#             i += 2
#         else:
#             updated.append(tokens[i])
#             i += 1
#     return updated


# def bpe_train(text: str, vocab_size: int, unk_token: str = "<unk>") -> tuple[dict[str, int], list[tuple[str, str]]]:
#     """Học BPE trên ký tự đến khi đạt mục tiêu hoặc hết cặp xuất hiện lặp lại.
#     Kích thước mục tiêu tính cả đơn vị chưa biết (<unk>) và các ký tự huấn luyện.
#     Luôn giữ toàn bộ ký tự ban đầu, cả khi số lượng đã vượt mục tiêu.
#     Nếu hòa tần suất, chọn cặp xuất hiện trước trong các khối huấn luyện.
#     """
#     if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
#         raise ValueError("vocab_size phải là số nguyên dương")
#     vocab = {unk_token: 0}
#     for char in sorted(set(text)):
#         if char not in vocab:
#             vocab[char] = len(vocab)
#     merges = []
#     token_seqs = [list(chunk) for chunk in _bpe_chunks(text)]
#     while len(vocab) < vocab_size:
#         pair_counts = Counter()
#         for seq in token_seqs:
#             pair_counts.update(zip(seq, seq[1:]))
#         if not pair_counts:
#             break
#         best_pair, count = pair_counts.most_common(1)[0]
#         if count < 2:
#             break

#         merges.append(best_pair)
#         merged_token = best_pair[0] + best_pair[1]
#         if merged_token not in vocab:
#             vocab[merged_token] = len(vocab)
#         token_seqs = [_merge_pair(seq, best_pair) for seq in token_seqs]

#         total_tokens = sum(len(seq) for seq in token_seqs)
#         print(
#             f"\rVocab: {len(vocab)}/{vocab_size} | Merges: {len(merges)} | "
#             f"Tokens: {total_tokens} | Gộp: {best_pair[0]!r}+{best_pair[1]!r} ({count})   ",
#             end="",
#             flush=True,
#         )
#     print()  # Xuống dòng
#     return vocab, merges

def _merge_pair(tokens: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Gộp các lần xuất hiện không chồng lấn của một cặp trên tuple, từ trái sang phải."""
    updated: list[str] = []
    i = 0
    n = len(tokens)
    left, right = pair
    merged = left + right
    while i < n:
        if i + 1 < n and tokens[i] == left and tokens[i + 1] == right:
            updated.append(merged)
            i += 2
        else:
            updated.append(tokens[i])
            i += 1
    return tuple(updated)


def bpe_train(
    text: str,
    vocab_size: int,
    unk_token: str = "<unk>",
    log_every: int = 25,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Học BPE trên ký tự đến khi đạt mục tiêu hoặc hết cặp xuất hiện lặp lại."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size phải là số nguyên dương")
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 0:
        raise ValueError("log_every phải là số nguyên không âm")

    vocab: dict[str, int] = {unk_token: 0}
    for char in sorted(set(text)):
        if char not in vocab:
            vocab[char] = len(vocab)

    merges: list[tuple[str, str]] = []
    chunk_counts: Counter[tuple[str, ...]] = Counter(
        tuple(chunk) for chunk in _bpe_chunks(text)
    )

    while len(vocab) < vocab_size:
        pair_counts: Counter[tuple[str, str]] = Counter()
        for seq, freq in chunk_counts.items():
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += freq

        if not pair_counts:
            break

        best_pair, count = pair_counts.most_common(1)[0]
        if count < 2:
            break

        merges.append(best_pair)
        merged_token = best_pair[0] + best_pair[1]
        if merged_token not in vocab:
            vocab[merged_token] = len(vocab)

        next_counts: Counter[tuple[str, ...]] = Counter()
        for seq, freq in chunk_counts.items():
            # Hàm merge tự giữ nguyên seq nếu cặp không liền kề.
            next_counts[_merge_pair(seq, best_pair)] += freq
        chunk_counts = next_counts

        if log_every > 0 and len(merges) % log_every == 0:
            total_tokens = sum(len(seq) * freq for seq, freq in chunk_counts.items())
            info = (
                f"Vocab: {len(vocab)}/{vocab_size} | Merges: {len(merges)} | "
                f"Tokens: {total_tokens} | Gộp: {best_pair[0]!r}+{best_pair[1]!r} ({count})"
            )
            print(f"\r{info:<95}", end="", flush=True)

    if log_every > 0:
        total_tokens = sum(len(seq) * freq for seq, freq in chunk_counts.items())
        final_info = (
            f"Vocab: {len(vocab)}/{vocab_size} | Merges: {len(merges)} | "
            f"Tokens: {total_tokens}"
        )
        print(f"\r{final_info:<95}", flush=True)

    return vocab, merges

def bpe_split(text: str, vocab: dict[str, int], merges: list[tuple[str, str]]) -> list[str]:
    """Áp dụng lần lượt các phép gộp đã học, giữ cách chia khối như lúc học."""
    token_seqs = [list(chunk) for chunk in _bpe_chunks(text)]
    for left, right in merges:
        if left + right not in vocab:
            raise ValueError(f"Đơn vị sau gộp {left + right!r} không có trong từ vựng")
        token_seqs = [_merge_pair(seq, (left, right)) for seq in token_seqs]
    return [token for seq in token_seqs for token in seq]


class Tokenizer:
    """Quản lý từ vựng, ánh xạ mã định danh và các phép gộp BPE đã học."""

    def __init__(
        self,
        text: str,
        unk_token: str = "<unk>",
        level: str = "char",
        *,
        vocab_size: int = 1000,
        log_every: int = 25,
    ) -> None:
        if level not in {"char", "word", "subword", "byte"}:
            raise ValueError(f"Không hỗ trợ cấp độ tách: {level}")
        self.unk_token = unk_token
        self.stoi: dict[str | bytes, int] = {self.unk_token: 0}
        self.itos: dict[int, str | bytes] = {0: self.unk_token}
        self.level = level
        self.target_vocab_size = vocab_size
        self.log_every = log_every
        self.merges: list[tuple[str, str]] = []
        self.build_vocab(text)


    def split_tokens(self, text: str) -> list[str | bytes]:
        """Tách văn bản thành các đơn vị theo cấp độ đã chọn."""
        if self.level == "char":                        # Nhánh cho cấp độ ký tự
            return list(text)
        elif self.level == "word":                      # Nhánh cho cấp độ từ
            return re.findall(r"\w+|\s+|[^\w\s]", text)
        elif self.level == "subword":                   # Nhánh gộp ký tự bằng BPE
            return bpe_split(text, self.stoi, self.merges)
        elif self.level == "byte":                      # Nhánh cho cấp độ byte
            return [bytes([value]) for value in text.encode("utf-8")]
        raise ValueError(f"Không hỗ trợ cấp độ tách: {self.level}")


    def build_vocab(self, text: str) -> None:
        """Xây từ vựng; học thêm các phép gộp nếu chọn BPE."""
        if self.level == "subword":
            self.stoi, self.merges = bpe_train(
                text,
                self.target_vocab_size,
                self.unk_token,
                log_every=self.log_every,
            )
            self.itos = {idx: token for token, idx in self.stoi.items()}
            tokens = bpe_split(text, self.stoi, self.merges)
            print(f"Tổng số token: {len(tokens)} | Số token duy nhất: {len(set(tokens))}")
            return
        if self.level == "byte":
            unique_tokens = [bytes([value]) for value in range(256)]
        else:
            unique_tokens = sorted(set(self.split_tokens(text)))
        for token in unique_tokens:
            if token not in self.stoi:
                idx = len(self.stoi)
                self.stoi[token] = idx
                self.itos[idx] = token


    def encode(self, text: str) -> list[int]:
        """Đổi văn bản thành dãy mã định danh, dùng <unk> cho đơn vị chưa biết."""
        tokens = self.split_tokens(text)
        unk_id = self.stoi[self.unk_token]
        return [self.stoi.get(token, unk_id) for token in tokens]


    def decode(self, ids: list[int]) -> str:
        """Khôi phục văn bản từ các mã; ghép byte trước khi giải mã UTF-8."""
        if self.level == "byte":
            tokens = []
            for index in ids:
                token = self.itos.get(index)
                if not isinstance(token, bytes):
                    raise ValueError(
                        f"Mã {index} phải ánh xạ tới kiểu bytes, "
                        f"nhưng nhận được kiểu {type(token).__name__}."
                    )
                tokens.append(token)
            return b"".join(tokens).decode("utf-8")

        tokens = [self.itos.get(i, self.unk_token) for i in ids]
        return "".join(tokens)

    @property
    def vocab_size(self) -> int:
        """Trả về số đơn vị thực tế trong từ vựng, tính cả <unk>."""
        return len(self.stoi)

    def save(self, filepath: str) -> None:
        """Lưu mã định danh, kiểu dữ liệu và phép gộp ở định dạng JSON.

        Biểu diễn byte bằng chuỗi thập lục phân để đọc lại đúng kiểu ban đầu.
        """
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "vocab": [
                    {"id": idx, "type": "bytes" if isinstance(token, bytes) else "str",
                     "token": token.hex() if isinstance(token, bytes) else token}
                    for idx, token in sorted(self.itos.items())
                ],
                "unk_token": self.unk_token,
                "level": self.level,
                "merges": self.merges,
                "target_vocab_size": self.target_vocab_size,
            }, f, ensure_ascii=False, indent=4)

    def load(self, filepath: str) -> None:
        """Khôi phục từ vựng và thứ tự gộp; hỗ trợ định dạng từ điển chuỗi cũ."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "vocab" in data:
            self.itos = {
                entry["id"]: bytes.fromhex(entry["token"])
                if entry["type"] == "bytes" else entry["token"]
                for entry in data["vocab"]
            }
            self.stoi = {token: idx for idx, token in self.itos.items()}
        else:
            self.stoi = data["stoi"]
            self.itos = {int(k): v for k, v in data["itos"].items()}
        self.unk_token = data["unk_token"]
        self.level = data["level"]
        self.merges = [tuple(pair) for pair in data.get("merges", [])]
        self.target_vocab_size = data.get("target_vocab_size", 1000)
