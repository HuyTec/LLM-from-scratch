"""Các thành phần cơ bản cho decoder-only GPT."""
import math
import torch
import torch.nn.functional as F

#EMBEDDING\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\

def embedding_layer(vocab_size: int, embedding_dim: int) -> torch.nn.Embedding:
    assert type(vocab_size) is int and vocab_size > 0, "vocab_size phải là số nguyên dương"
    assert type(embedding_dim) is int and embedding_dim > 0, "embedding_dim phải là số nguyên dương"
    return torch.nn.Embedding(vocab_size, embedding_dim)


def position_embedding_layer(
    context_length: int, embedding_dim: int
) -> torch.nn.Embedding:
    assert type(context_length) is int and context_length > 0, "context_length phải là số nguyên dương"
    assert type(embedding_dim) is int and embedding_dim > 0, "embedding_dim phải là số nguyên dương"
    return torch.nn.Embedding(context_length, embedding_dim)

#ATTENTION\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\

def residual(X: torch.Tensor, F_X: torch.Tensor) -> torch.Tensor:
    """Cộng đầu vào X với đầu ra nhánh F(X), yêu cầu cùng kích thước."""
    if X.shape != F_X.shape:
        raise ValueError("X và F(X) phải có cùng kích thước")
    return X + F_X


class Attention(torch.nn.Module):
    """Một head causal self-attention, với d_v = d_k."""

    # SỬA ĐỔI: Attention giữ đúng vai trò một head; MultiHeadAttention mới
    # quản lý danh sách các head bên dưới.
    def __init__(self, embedding_dim: int, d_k: int, max_seq_len: int = 1024) -> None:
        super().__init__()
        assert type(embedding_dim) is int and embedding_dim > 0, "embedding_dim phải là số nguyên dương"
        assert type(d_k) is int and d_k > 0, "d_k phải là số nguyên dương"
        assert type(max_seq_len) is int and max_seq_len > 0, "max_seq_len phải là số nguyên dương"

        self.embedding_dim = embedding_dim
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        self.W_q = torch.nn.Parameter(torch.empty(embedding_dim, d_k))
        self.W_k = torch.nn.Parameter(torch.empty(embedding_dim, d_k))
        self.W_v = torch.nn.Parameter(torch.empty(embedding_dim, d_k))

        std = 1.0 / math.sqrt(embedding_dim)
        for param in (self.W_q, self.W_k, self.W_v):
            torch.nn.init.normal_(param, mean=0.0, std=std)

        causal_mask = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    # def mask(self, scores: torch.Tensor) -> torch.Tensor: # mask thủ công
    #     """Che các vị trí Key nằm sau vị trí Query."""
    #     seq_len = scores.shape[-1]
    #     future_mask = torch.triu(
    #         torch.ones(
    #             seq_len,
    #             seq_len,
    #             dtype=torch.bool,
    #             device=scores.device,
    #         ),
    #         diagonal=1,
    #     )
    #     return scores.masked_fill(future_mask, float("-inf"))

    def mask(self, scores: torch.Tensor) -> torch.Tensor:
        """Che các vị trí Key nằm sau vị trí Query."""
        seq_len = scores.shape[-1]
        if seq_len > self.causal_mask.shape[0]:
            raise ValueError(
                f"seq_len ({seq_len}) vượt quá max_seq_len ({self.causal_mask.shape[0]})"
            )
        future_mask = self.causal_mask[:seq_len, :seq_len].to(device=scores.device)
        return scores.masked_fill(future_mask, float("-inf"))

    def forward(
        self,
        X: torch.Tensor,
        debug: bool = False,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Tính causal attention và tùy chọn ghi log kích thước."""
        if X.ndim != 3:
            raise ValueError("X phải có shape (batch, tokens, embedding_dim)")

        if X.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"X cần {self.embedding_dim} chiều đặc trưng, "
                f"nhưng nhận được {X.shape[-1]}"
            )
        # CODE CŨ: Q/K/V từng phép nhân riêng vẫn được giữ lại trong logic này.
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v

        if debug:
            print("X shape:", X.shape)
            print("Q shape:", Q.shape)
            print("K shape:", K.shape)
            print("V shape:", V.shape)
        # CODE CŨ: manual attention được giữ để kiểm tra attention weights.
        # scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # if debug:
        #     print("Scores shape:", scores.shape)
        # masked_scores = self.mask(scores)
        # if debug:
        #     print("Masked scores shape:", masked_scores.shape)
        # attention_weights = torch.softmax(masked_scores, dim=-1)
        # if debug:
        #     print("Attention weights shape:", attention_weights.shape)
        # SỬA ĐỔI: training dùng kernel SDPA; chỉ dựng scores khi cần weights.
        if return_weights:
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
            masked_scores = self.mask(scores)
            attention_weights = torch.softmax(masked_scores, dim=-1)
            context_vectors = attention_weights @ V
        else:
            context_vectors = torch.nn.functional.scaled_dot_product_attention(
                Q.unsqueeze(1), K.unsqueeze(1), V.unsqueeze(1), is_causal=True
            ).squeeze(1)
        if debug:
            print("Context vectors shape:", context_vectors.shape)

        if return_weights:
            return context_vectors, attention_weights
        return context_vectors


class MultiHeadAttention(torch.nn.Module):
    """Nối các head attention rồi chiếu về số chiều embedding ban đầu."""

    def __init__(
        self, embedding_dim: int, num_heads: int, head_dim: int,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()

        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("head_dim", head_dim),
            ("max_seq_len", max_seq_len),
        ):
            assert type(value) is int and value > 0, f"{name} phải là số nguyên dương"
        assert embedding_dim == num_heads * head_dim, "embedding_dim phải bằng num_heads * head_dim"

        self.heads = torch.nn.ModuleList([
            Attention(embedding_dim, head_dim, max_seq_len)
            for _ in range(num_heads)
        ])
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        # Nối các head rồi chiếu về embedding_dim.
        concat_dim = num_heads * head_dim
        self.W_o = torch.nn.Parameter(
            torch.randn(concat_dim, embedding_dim)
            / math.sqrt(concat_dim)
        )

    def forward(
        self,
        X: torch.Tensor,
        debug: bool = False,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        head_outputs = []
        head_weights = []

        for i, head in enumerate(self.heads):
            if debug:
                print(f"\nHead {i + 1}")

            # SỬA ĐỔI: chỉ lấy weights khi caller yêu cầu; nếu không, head
            # dùng SDPA để tránh tạo ma trận attention trung gian.
            if return_weights:
                Z, A = head(X, debug=debug, return_weights=True)
                head_weights.append(A)
            else:
                Z = head(X, debug=debug, return_weights=False)

            head_outputs.append(Z)

        combined = torch.cat(head_outputs, dim=-1)
        output = combined @ self.W_o

        if debug:
            print("\nConcatenate shape:", combined.shape)
            print("Output shape:", output.shape)

        if return_weights:
            return output, head_weights

        return output
    
#LN\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\

class LayerNorm(torch.nn.Module):
    """Chuẩn hóa chiều đặc trưng cuối rồi co giãn và dịch bằng tham số học được."""

    def __init__(self, embedding_dim: int, epsilon: float = 1e-5) -> None:
        super().__init__()
        assert type(embedding_dim) is int and embedding_dim > 0, "embedding_dim phải là số nguyên dương"
        assert (
            type(epsilon) in (int, float) and math.isfinite(epsilon) and epsilon > 0
        ), "epsilon phải là số hữu hạn lớn hơn 0"
        self.epsilon = epsilon
        self.gama = torch.nn.Parameter(torch.ones(embedding_dim))
        self.beta = torch.nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        mean = X.mean(dim=-1, keepdim=True)
        var = X.var(dim=-1, keepdim=True, unbiased=False)
        X_norm = (X - mean) / torch.sqrt(var + self.epsilon)
        return self.gama * X_norm + self.beta

## FNN\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\

class Linear(torch.nn.Module):
    """Biến đổi affine cho cả bước expansion và projection của FFN."""

    def __init__(self, input_feature_dim: int, out_features_dim: int, bias: bool = True) -> None:
        super().__init__()
        assert type(input_feature_dim) is int and input_feature_dim > 0, "input_feature_dim phải là số nguyên dương"
        assert type(out_features_dim) is int and out_features_dim > 0, "out_features_dim phải là số nguyên dương"
        if type(bias) is not bool:
            raise ValueError("bias phải là bool")

        self.weight = torch.nn.Parameter(torch.empty(out_features_dim, input_feature_dim))
        # SỬA ĐỔI: dùng API có dấu gạch dưới để khởi tạo in-place, không deprecated.
        torch.nn.init.xavier_uniform_(self.weight)

        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(out_features_dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, X: torch.Tensor, debug: bool = False) -> torch.Tensor:
        return F.linear(X, self.weight, self.bias)


class GELU(torch.nn.Module):
    """Kích hoạt GELU theo công thức xấp xỉ tanh đã viết trong notebook."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1 + torch.tanh(
                (2 / torch.pi) ** 0.5 * (x + 0.044715 * x**3)
            )
        )

class FeedForward(torch.nn.Module):
    """Mở rộng feature, áp dụng GELU rồi chiếu về embedding cho từng token."""

    def __init__(self, embedding_dim: int, expansion_dim: int, num_hidden_layers: int = 1, bias: bool = True) -> None:
        super().__init__()
        for name, value in (
            ("embedding_dim", embedding_dim),
            ("expansion_dim", expansion_dim),
            ("num_hidden_layers", num_hidden_layers),
        ):
            assert type(value) is int and value > 0, f"{name} phải là số nguyên dương"
        
        layers = []

        for i in range(num_hidden_layers):
            in_dim = embedding_dim if i == 0 else expansion_dim

            layers.append(Linear(in_dim, expansion_dim, bias=bias))
            layers.append(GELU())

        # Projection về embedding_dim
        layers.append(Linear(expansion_dim, embedding_dim, bias=bias))

        self.ffn = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)

#\\\\\\\\\\\\\\\\\\\\\\\TRANSFORMER-BLOCK\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\

class TransformerBlock(torch.nn.Module):
    """Một block Pre-LN: hai nhánh Attention/FFN với residual riêng."""

    def __init__(
        self,
        embedding_dim: int,
        num_attention_head: int,
        num_head_dim: int,
        expansion_coef: int,
        num_hidden_layers: int = 1,
        layer_norm_epsilon: float = 1e-5,
        bias: bool = True,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_attention_head", num_attention_head),
            ("num_head_dim", num_head_dim),
            ("expansion_coef", expansion_coef),
            ("num_hidden_layers", num_hidden_layers),
        ):
            assert type(value) is int and value > 0, f"{name} phải là số nguyên dương"
        self.norm1 = LayerNorm(embedding_dim=embedding_dim, epsilon=layer_norm_epsilon)
        # SỬA ĐỔI: truyền giới hạn context xuống attention để causal mask hợp lệ.
        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_attention_head,
            head_dim=num_head_dim,
            max_seq_len=max_seq_len,
        )
        self.norm2 = LayerNorm(embedding_dim=embedding_dim, epsilon=layer_norm_epsilon)
        self.fnn = FeedForward(embedding_dim=embedding_dim, expansion_dim=embedding_dim*expansion_coef, num_hidden_layers = num_hidden_layers, bias=bias)

    def forward(
        self,
        X: torch.Tensor,
        debug: bool = False,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Tính block và tùy chọn trả trọng số attention của từng head."""
        assert X.ndim == 3, "X phải có shape [batch, tokens, embedding_dim]"
        assert X.shape[-1] == self.norm1.gama.numel(), "Số feature của X không khớp embedding_dim"

        ln1x = self.norm1(X)
        attention_result = self.attention(
            ln1x, debug=debug, return_weights=return_weights
        )
        if return_weights:
            attention_output, weights = attention_result
        else:
            attention_output = attention_result
        H = residual(X, attention_output)

        ln2x = self.norm2(H)
        fnn_output = self.fnn(ln2x)
        Y = residual(H, fnn_output)
        if debug:
            print("LN1 shape:", ln1x.shape)
            print("H shape:", H.shape)
            print("LN2 shape:", ln2x.shape)
            print("FFN output shape:", fnn_output.shape)
            print("Block output shape:", Y.shape)
        if return_weights:
            return Y, weights
        return Y

##//////////////////////////////////////////GPT-2-BASIC/////////////////////////////////////

class GPT(torch.nn.Module):
    """Nhận embedding, chạy các block Pre-LN rồi trả logits [B, T, vocab_size]."""
    def __init__(
        self,
        num_blocks: int,
        embedding_dim: int,
        num_attention_head: int,
        num_head_dim: int,
        expansion_coef: int,
        vocab_size: int,
        num_hidden_layers: int = 1,
        layer_norm_epsilon: float = 1e-5,
        bias: bool = True,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        assert type(num_blocks) is int and num_blocks > 0, "num_blocks phải là số nguyên dương"
        self.blocks = torch.nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_attention_head=num_attention_head,
                num_head_dim=num_head_dim,
                expansion_coef=expansion_coef,
                num_hidden_layers=num_hidden_layers,
                layer_norm_epsilon=layer_norm_epsilon,
                bias=bias,
                max_seq_len=max_seq_len,
            )
            for _ in range(num_blocks)
        ])

        self.final_norm = LayerNorm(embedding_dim, epsilon=layer_norm_epsilon)
        self.lm_head = Linear(embedding_dim, vocab_size, bias=bias)

    def forward(self, X: torch.Tensor, debug: bool = False) -> torch.Tensor:
        """Giữ nguyên batch/token qua các block, chiếu feature ra vocabulary ở cuối."""
        for i, block in enumerate(self.blocks):
            input_shape = tuple(X.shape)
            X = block(X)
            if debug:
                print(f"Block {i + 1}: {input_shape} → {tuple(X.shape)}")
        X = self.final_norm(X)
        logits = self.lm_head(X)
        return logits
