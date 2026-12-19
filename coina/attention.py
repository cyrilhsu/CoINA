"""Single-head communication-native attention with scaled dot-product scoring.

The query provider remains application-defined. DomainScorer runs at each
private-state provider; LogitAggregator runs wherever the scores are collected.
The caller is responsible for transport and any distributed-training protocol.
"""

import math

import torch
from torch import Tensor, nn


class DomainScorer(nn.Module):
    """Encode a private state and return one scalar logit per request token.

    Args:
        encoder: Any PyTorch module that maps one private state per batch
            element to a key tensor of shape (B, attention_dim).
        attention_dim: Shared query and key dimension.

    Inputs:
        queries: (B, N, attention_dim), where N is the number of queries.
        state: A tensor accepted by encoder, with B private samples.

    Returns:
        Tensor of shape (B, N) containing scaled dot-product logits.
        Neither the private state nor its encoded key is returned.
    """

    def __init__(self, encoder: nn.Module, attention_dim: int) -> None:
        super().__init__()
        if attention_dim <= 0:
            raise ValueError("attention_dim must be positive.")
        self.encoder = encoder
        self.attention_dim = attention_dim
        self.scale = math.sqrt(attention_dim)

    def forward(self, queries: Tensor, state: Tensor) -> Tensor:
        if queries.ndim != 3 or queries.shape[-1] != self.attention_dim:
            raise ValueError("queries must have shape (B, N, attention_dim).")
        key = self.encoder(state)
        if key.shape != (queries.shape[0], self.attention_dim):
            raise ValueError("encoder must return a key of shape (B, attention_dim).")
        return (queries * key.unsqueeze(1)).sum(dim=-1) / self.scale


class LogitAggregator(nn.Module):
    """Normalize domain logits and aggregate state-independent learnable values.

    Args:
        num_domains: Fixed number of registered state providers, in a stable order.
        value_dim: Dimension of each learnable value, which need not equal
            the query/key dimension.

    Inputs:
        logits: (B, N, M), where M is num_domains.

    Returns:
        Tensor of shape (B, N, value_dim) containing the attention context.

    The trainable parameter values has shape (M, value_dim) and is independent
    of the current private state. Only the logits depend on private inputs.
    """

    def __init__(self, num_domains: int, value_dim: int) -> None:
        super().__init__()
        if num_domains <= 0 or value_dim <= 0:
            raise ValueError("num_domains and value_dim must be positive.")
        self.values = nn.Parameter(torch.empty(num_domains, value_dim))
        nn.init.normal_(self.values, std=1 / math.sqrt(value_dim))

    def forward(self, logits: Tensor) -> Tensor:
        if logits.ndim != 3 or logits.shape[-1] != self.values.shape[0]:
            raise ValueError("logits must have shape (B, N, num_domains).")
        return logits.softmax(dim=-1) @ self.values
