"""Mã hóa và giải mã văn bản theo ký tự, từ, byte hoặc BPE trên ký tự."""
from collections import Counter
import heapq
import re
import json


# CODE CŨ: mỗi từ, khoảng trắng và dấu câu là một chunk độc lập. BPE không
# thể học các token băng qua ranh giới như " the" hoặc "word,".
# def _bpe_chunks(text: str) -> list[str]:
#     """Tách và giữ nguyên ranh giới từ, khoảng trắng và dấu câu."""
#     return re.findall(r"\w+|\s+|[^\w\s]", text)


def _bpe_chunks(text: str, chunk_length: int | None = None) -> list[str]:
    """Tách BPE thành vùng có giới hạn chiều dài.

    ``chunk_length=None`` giữ hành vi cũ: không gộp qua từ/khoảng trắng/
    dấu câu. Khi đặt số dương, các mảnh regex liền nhau được gom thành vùng
    lớn hơn; BPE được phép học qua ranh giới trong vùng đó.
    """
    if chunk_length is not None and (
        isinstance(chunk_length, bool)
        or not isinstance(chunk_length, int)
        or chunk_length <= 0
    ):
        raise ValueError("chunk_length phải là số nguyên dương hoặc None")

    pieces = re.findall(r"\w+|\s+|[^\w\s]", text)
    if chunk_length is None:
        return pieces

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_length:
            chunks.append(current)
            current = ""
        if len(piece) > chunk_length:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece)
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks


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


def _bpe_train_linked(
    text: str,
    vocab_size: int,
    unk_token: str = "<unk>",
    log_every: int = 25,
    chunk_length: int | None = None,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Học BPE bằng linked-list, pair map và max-heap.

    Mỗi node là một token đang sống. Khi gộp hai node, chỉ các cạnh lân cận
    được cập nhật; không cần dựng lại toàn bộ chuỗi sau từng merge.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size phải là số nguyên dương")
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 0:
        raise ValueError("log_every phải là số nguyên không âm")

    vocab: dict[str, int] = {unk_token: 0}
    for char in sorted(set(text)):
        if char not in vocab:
            vocab[char] = len(vocab)

    node_tokens: list[str] = []
    previous: list[int] = []
    following: list[int] = []
    active: list[bool] = []
    for chunk in _bpe_chunks(text, chunk_length):
        first = len(node_tokens)
        for token in chunk:
            node_tokens.append(token)
            previous.append(len(node_tokens) - 2 if len(node_tokens) > first + 1 else -1)
            following.append(-1)
            active.append(True)
            if len(node_tokens) > first + 1:
                following[-2] = len(node_tokens) - 1

    pair_counts: Counter[tuple[str, str]] = Counter()
    occurrences: dict[tuple[str, str], set[int]] = {}
    heap: list[tuple[int, int, int, tuple[str, str], int]] = []
    pair_versions: dict[tuple[str, str], int] = {}

    def add_edge(left: int, right: int, push_heap: bool = True) -> None:
        if left < 0 or right < 0 or not active[left] or not active[right]:
            return
        if following[left] != right or previous[right] != left:
            return
        pair = (node_tokens[left], node_tokens[right])
        pair_counts[pair] += 1
        pair_versions[pair] = pair_versions.get(pair, 0) + 1
        occurrences.setdefault(pair, set()).add(left)
        if push_heap:
            heapq.heappush(
                heap,
                (
                    -pair_counts[pair],
                    min(occurrences[pair]),
                    pair_versions[pair],
                    pair,
                    left,
                ),
            )

    def remove_edge(left: int, right: int) -> None:
        if left < 0 or right < 0 or not active[left] or not active[right]:
            return
        if following[left] != right or previous[right] != left:
            return
        pair = (node_tokens[left], node_tokens[right])
        pair_counts[pair] -= 1
        pair_versions[pair] = pair_versions.get(pair, 0) + 1
        occurrences[pair].discard(left)
        if pair_counts[pair] <= 0:
            del pair_counts[pair]
            del occurrences[pair]
        else:
            heapq.heappush(
                heap,
                (
                    -pair_counts[pair],
                    min(occurrences[pair]),
                    pair_versions[pair],
                    pair,
                    min(occurrences[pair]),
                ),
            )

    for left, right in enumerate(following):
        add_edge(left, right, push_heap=False)
    for pair, count in pair_counts.items():
        first_left = min(occurrences[pair])
        heapq.heappush(
            heap,
            (-count, first_left, pair_versions[pair], pair, first_left),
        )

    merges: list[tuple[str, str]] = []
    total_tokens = sum(active)
    while len(vocab) < vocab_size and pair_counts:
        best_pair: tuple[str, str] | None = None
        best_count = 0
        while heap:
            negative_count, _, version, candidate, left = heapq.heappop(heap)
            current_count = pair_counts.get(candidate, 0)
            if negative_count != -current_count:
                continue
            if version != pair_versions.get(candidate, 0):
                continue
            if left not in occurrences.get(candidate, set()):
                continue
            right = following[left]
            if right < 0 or (node_tokens[left], node_tokens[right]) != candidate:
                continue
            best_pair = candidate
            best_count = current_count
            break
        if best_pair is None or best_count < 2:
            break

        merges.append(best_pair)
        merged_token = best_pair[0] + best_pair[1]
        if merged_token not in vocab:
            vocab[merged_token] = len(vocab)

        # Snapshot giữ thứ tự trái -> phải để tránh merge chồng lấn.
        candidates = sorted(occurrences.get(best_pair, set()))
        last_right = -1
        for left in candidates:
            if not active[left] or left <= last_right:
                continue
            right = following[left]
            if right < 0 or not active[right]:
                continue
            if (node_tokens[left], node_tokens[right]) != best_pair:
                continue

            before = previous[left]
            after = following[right]
            remove_edge(before, left)
            remove_edge(left, right)
            remove_edge(right, after)

            node_tokens[left] += node_tokens[right]
            active[right] = False
            following[left] = after
            if after >= 0:
                previous[after] = left
            total_tokens -= 1
            last_right = right

            add_edge(before, left)
            add_edge(left, after)

        if log_every > 0 and len(merges) % log_every == 0:
            info = (
                f"Vocab: {len(vocab)}/{vocab_size} | Merges: {len(merges)} | "
                f"Tokens: {total_tokens} | Gộp: {best_pair[0]!r}+{best_pair[1]!r} ({best_count})"
            )
            print(f"\r{info:<95}", end="", flush=True)

    if log_every > 0:
        final_info = (
            f"Vocab: {len(vocab)}/{vocab_size} | Merges: {len(merges)} | "
            f"Tokens: {total_tokens}"
        )
        print(f"\r{final_info:<95}", flush=True)
    return vocab, merges


def bpe_train(
    text: str,
    vocab_size: int,
    unk_token: str = "<unk>",
    log_every: int = 25,
    chunk_length: int | None = None,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Học BPE trên ký tự đến khi đạt mục tiêu hoặc hết cặp xuất hiện lặp lại."""
    # SỬA ĐỔI: dùng linked-list + hash map + heap để cập nhật cục bộ.
    return _bpe_train_linked(text, vocab_size, unk_token, log_every, chunk_length)

    # CODE CŨ: Counter quét lại toàn bộ chunk_counts sau mỗi merge.
    # Giữ bên dưới để đối chiếu logic cũ; không còn được gọi trong pipeline.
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
        tuple(chunk) for chunk in _bpe_chunks(text, chunk_length)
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

def _bpe_split_legacy(
    text: str,
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    chunk_length: int | None = None,
) -> list[str]:
    """CODE CŨ: áp từng merge lên toàn bộ các chunk."""
    token_seqs = [list(chunk) for chunk in _bpe_chunks(text, chunk_length)]
    for left, right in merges:
        if left + right not in vocab:
            raise ValueError(f"Đơn vị sau gộp {left + right!r} không có trong từ vựng")
        token_seqs = [_merge_pair(seq, (left, right)) for seq in token_seqs]
    return [token for seq in token_seqs for token in seq]


def bpe_split(
    text: str,
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    chunk_length: int | None = None,
) -> list[str]:
    """Áp dụng BPE theo rank, tránh quét lại mọi chunk cho từng merge."""
    for left, right in merges:
        if left + right not in vocab:
            raise ValueError(f"Đơn vị sau gộp {left + right!r} không có trong từ vựng")
    rank = {pair: index for index, pair in enumerate(merges)}
    output: list[str] = []
    for chunk in _bpe_chunks(text, chunk_length):
        sequence = tuple(chunk)
        while len(sequence) > 1:
            candidates = [
                (rank[pair], pair)
                for pair in zip(sequence, sequence[1:])
                if pair in rank
            ]
            if not candidates:
                break
            _, best_pair = min(candidates, key=lambda item: item[0])
            sequence = _merge_pair(sequence, best_pair)
        output.extend(sequence)
    return output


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
        chunk_length: int | None = None,
    ) -> None:
        if level not in {"char", "word", "subword", "byte"}:
            raise ValueError(f"Không hỗ trợ cấp độ tách: {level}")
        self.unk_token = unk_token
        self.stoi: dict[str | bytes, int] = {self.unk_token: 0}
        self.itos: dict[int, str | bytes] = {0: self.unk_token}
        self.level = level
        self.target_vocab_size = vocab_size
        self.log_every = log_every
        self.chunk_length = chunk_length
        self.merges: list[tuple[str, str]] = []
        self.build_vocab(text)


    def split_tokens(self, text: str) -> list[str | bytes]:
        """Tách văn bản thành các đơn vị theo cấp độ đã chọn."""
        if self.level == "char":                        # Nhánh cho cấp độ ký tự
            return list(text)
        elif self.level == "word":                      # Nhánh cho cấp độ từ
            return re.findall(r"\w+|\s+|[^\w\s]", text)
        elif self.level == "subword":                   # Nhánh gộp ký tự bằng BPE
            return bpe_split(text, self.stoi, self.merges, self.chunk_length)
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
                chunk_length=self.chunk_length,
            )
            self.itos = {idx: token for token, idx in self.stoi.items()}
            # CODE CŨ: luôn in thống kê, kể cả khi chỉ tạo đối tượng rỗng để load.
            # print(f"Tổng số token: {len(tokens)} | Số token duy nhất: {len(set(tokens))}")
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
                "chunk_length": self.chunk_length,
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
        self.chunk_length = data.get("chunk_length")
