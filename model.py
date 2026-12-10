"""Các thành phần cơ bản cho decoder-only GPT."""
import math
import torch

def embedding_layer(vocab_size: int, embedding_dim: int) -> torch.nn.Embedding:
    return torch.nn.Embedding(vocab_size, embedding_dim)


def position_embedding_layer(context_length: int, embedding_dim: int) -> torch.nn.Embedding:
    return torch.nn.Embedding(context_length, embedding_dim)


def residual(X: torch.Tensor, F_X: torch.Tensor) -> torch.Tensor:
    """Cộng đầu vào X với đầu ra nhánh F(X), yêu cầu cùng kích thước."""
    if X.shape != F_X.shape:
        raise ValueError("X và F(X) phải có cùng kích thước")
    return X + F_X


class Attention(torch.nn.Module):
    """Một head causal self-attention, với d_v = d_k."""
    def __init__(self, embedding_dim: int, d_k: int) -> None:
        super().__init__()
        if embedding_dim <= 0 or d_k <= 0:
            raise ValueError("embedding_dim và d_k phải lớn hơn 0")
        self.embedding_dim = embedding_dim
        self.d_k = d_k
        self.W_q = torch.nn.Parameter(torch.empty(embedding_dim, d_k))
        self.W_k = torch.nn.Parameter(torch.empty(embedding_dim, d_k))
        self.W_v = torch.nn.Parameter(torch.empty(embedding_dim, d_k))
        # Giảm độ lớn khởi tạo so với randn có độ lệch chuẩn bằng 1.
        std = 1 / math.sqrt(embedding_dim)
        torch.nn.init.normal_(self.W_q, mean=0.0, std=std)
        torch.nn.init.normal_(self.W_k, mean=0.0, std=std)
        torch.nn.init.normal_(self.W_v, mean=0.0, std=std)

    def mask(self, scores: torch.Tensor) -> torch.Tensor:
        """Che các vị trí Key nằm sau vị trí Query."""
        seq_len = scores.shape[-1]
        future_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=scores.device,
            ),
            diagonal=1,
        )
        return scores.masked_fill(future_mask, float("-inf"))

    def forward(self, X: torch.Tensor, debug: bool = False, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Tính causal attention và tùy chọn ghi log kích thước."""
        if X.ndim != 3:
            raise ValueError("X phải có shape (batch, tokens, embedding_dim)")

        if X.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"X cần {self.embedding_dim} chiều đặc trưng, "
                f"nhưng nhận được {X.shape[-1]}"
            )
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v
        if debug:
            print("X shape:", X.shape)
            print("Q shape:", Q.shape)
            print("K shape:", K.shape)
            print("V shape:", V.shape)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if debug:
            print("Scores shape:", scores.shape)
        masked_scores = self.mask(scores)
        if debug:
            print("Masked scores shape:", masked_scores.shape)
        attention_weights = torch.softmax(masked_scores, dim=-1)
        if debug:
            print("Attention weights shape:", attention_weights.shape)
        context_vectors = attention_weights @ V
        if debug:
            print("Context vectors shape:", context_vectors.shape)
        if return_weights:
            return context_vectors, attention_weights
        return context_vectors

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, head_dim: int) -> None:
        super().__init__()

        if min(embedding_dim, num_heads, head_dim) <= 0:
            raise ValueError("Các kích thước phải lớn hơn 0")

        self.heads = torch.nn.ModuleList([
            Attention(embedding_dim, head_dim)
            for _ in range(num_heads)
        ])

        # Nối các head rồi chiếu về embedding_dim.
        concat_dim = num_heads * head_dim
        self.W_o = torch.nn.Parameter(
            torch.randn(concat_dim, embedding_dim)
            / math.sqrt(concat_dim)
        )

    def forward(self, X: torch.Tensor, debug: bool = False, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        head_outputs = []
        head_weights = []

        for i, head in enumerate(self.heads):
            if debug:
                print(f"\nHead {i + 1}")

            Z, A = head(X, debug=debug, return_weights=True)

            head_outputs.append(Z)
            head_weights.append(A)

        combined = torch.cat(head_outputs, dim=-1)
        output = combined @ self.W_o

        if debug:
            print("\nConcatenate shape:", combined.shape)
            print("Output shape:", output.shape)

        if return_weights:
            return output, head_weights

        return output


class LayerNorm(torch.nn.Module):
    """Chuẩn hóa chiều đặc trưng cuối rồi co giãn và dịch bằng tham số học được."""

    def __init__(self, embedding_dim: int, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.gama = torch.nn.Parameter(torch.ones(embedding_dim))
        self.beta = torch.nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        mean = X.mean(dim=-1, keepdim=True)
        var = X.var(dim=-1, keepdim=True, unbiased=False)
        X_norm = (X-mean)/torch.sqrt(var+self.epsilon)
        return self.gama * X_norm + self.beta
