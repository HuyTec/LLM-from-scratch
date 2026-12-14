"""Generate continuations from a checkpoint and its tokenizer."""
from pathlib import Path

import torch
from model import GPT
from tokenizer import Tokenizer

def generate_greedy(
    prompt: str,
    tokenizer: Tokenizer,
    gpt: GPT,
    token_embedding: torch.nn.Embedding,
    position_embedding: torch.nn.Embedding,
    context_length: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
    debug: bool = False,
) -> str:
    """Sinh văn bản greedy; debug in top-k token, logit và xác suất mỗi bước."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens phải không âm")
    if context_length <= 0:
        raise ValueError("context_length phải là số nguyên dương")
    if temperature <= 0:
        raise ValueError("temperature phải lớn hơn 0")
    gpt.eval()
    token_embedding.eval()
    position_embedding.eval()

    ids = tokenizer.encode(prompt)
    generated_ids = list(ids)

    with torch.no_grad():
        for step in range(max_new_tokens):
            context_ids = generated_ids[-context_length:]

            x = torch.tensor(
                context_ids,
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)

            position_ids = torch.arange(x.shape[1], device=device)

            embeddings = token_embedding(x) + position_embedding(position_ids)

            logits = gpt(embeddings)

            next_token_logits = logits[:, -1, :]  # Chỉ dự đoán token tiếp theo.

            # next_token = torch.argmax(next_token_logits, dim=-1).item()
            probabilities = torch.softmax(
                next_token_logits / temperature,
                dim=-1,
            )
            next_token = torch.multinomial(probabilities, num_samples=1).item()

            if debug:
                top_k = min(5, probabilities.shape[-1])
                top_probabilities, top_ids = torch.topk(probabilities, top_k, dim=-1)

                print(f"Bước {step + 1}/{max_new_tokens}")
                for token_id, logit, probability in zip(
                    top_ids[0].tolist(),
                    next_token_logits[0, top_ids[0]].tolist(),
                    top_probabilities[0].tolist(),
                ):
                    token_text = tokenizer.decode([token_id])
                    token_text = repr(token_text)
                    print(
                        f"  id={token_id:>3} token={token_text:<12} "
                        f"logit={logit:>9.4f} probability={probability:.6f}"
                    )
                print(
                    f"  Chọn: {repr(tokenizer.decode([next_token]))}"
                )

            generated_ids.append(next_token)

        return tokenizer.decode(generated_ids)

def load_checkpoint(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    device: str | torch.device = "cpu",
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    tokenizer = Tokenizer("", level="char")
    tokenizer.load(tokenizer_path)

    gpt = GPT(
        num_blocks=config["num_blocks"],
        embedding_dim=config["embedding_dim"],
        num_attention_head=config["num_attention_head"],
        num_head_dim=config["num_head_dim"],
        expansion_coef=config["expansion_coef"],
        vocab_size=config["vocab_size"],
        num_hidden_layers=config.get("num_hidden_layers", 1),
        layer_norm_epsilon=config.get("layer_norm_epsilon", 1e-5),
        bias=config.get("bias", True),
        max_seq_len=config.get("max_seq_len", config["context_length"]),
    ).to(device)

    token_embedding = torch.nn.Embedding(
        config["vocab_size"],
        config["embedding_dim"],
    ).to(device)

    position_embedding = torch.nn.Embedding(
        config["context_length"],
        config["embedding_dim"],
    ).to(device)

    gpt.load_state_dict(checkpoint["gpt"])
    token_embedding.load_state_dict(checkpoint["token_embedding"])
    position_embedding.load_state_dict(checkpoint["position_embedding"])

    return (
        tokenizer,
        gpt,
        token_embedding,
        position_embedding,
        config,
    )
