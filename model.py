"""Các thành phần cơ bản cho decoder-only GPT."""
import math
import torch

def embedding_layer(vocab_size, embedding_dim):
    return torch.nn.Embedding(vocab_size, embedding_dim)


def position_embedding_layer(context_length, embedding_dim):
    return torch.nn.Embedding(context_length, embedding_dim)


def residual(X, F_X):
    """Cộng đầu vào X với đầu ra nhánh F(X), yêu cầu cùng kích thước."""
    if X.shape != F_X.shape:
        raise ValueError("X và F(X) phải có cùng kích thước")
    return X + F_X


class Attention(torch.nn.Module):
    """Một head causal self-attention, với d_v = d_k."""
    def __init__(self, embedding_dim, d_k):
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

    def mask(self, scores):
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

    def forward(self, X, debug=False, return_weights=False):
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
    def __init__(self, embedding_dim, num_heads, head_dim):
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

    def forward(self, X, debug=False, return_weights=False):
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
