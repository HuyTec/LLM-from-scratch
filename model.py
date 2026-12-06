"""Define the decoder-only GPT."""

# TODO: Implement token and position embeddings, causal attention, and GPT blocks.
# TODO: Return logits with shape (batch, context, vocab_size).
import torch

def embedding_layer(vocab_size, embedding_dim):
    return torch.nn.Embedding(vocab_size, embedding_dim)


def position_embedding_layer(context_length, embedding_dim):
    return torch.nn.Embedding(context_length, embedding_dim)

