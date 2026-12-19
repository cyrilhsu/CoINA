"""Compare centralized and distributed scaled dot-product attention.

The same scoring function, queries, keys, and state-independent values are used
in both paths. This checks numerical equivalence of the computation, not
general equivalence to conventional attention with state-dependent values.
The paper uses an MLP compatibility function instead of a dot product.
"""

import torch
import torch.nn.functional as F
from torch import nn

from coina import DomainScorer, LogitAggregator


def run(dtype: torch.dtype) -> None:
    torch.manual_seed(14)
    batch_size, num_queries, num_domains, dim, value_dim = 5, 7, 9, 13, 11
    x = torch.randn(batch_size, num_queries, 8, dtype=dtype)
    state = torch.randn(batch_size, num_domains, 10, dtype=dtype)
    query_encoder = nn.Linear(8, dim, bias=False).to(dtype)
    # Independent domain-local key projections.
    domains = nn.ModuleList([
        DomainScorer(nn.Linear(10, dim, bias=False).to(dtype), dim)
        for _ in range(num_domains)
    ])
    aggregator = LogitAggregator(num_domains, value_dim).to(dtype)
    queries = query_encoder(x)

    # Centralized reference: Q, K, and the same shared value dictionary.
    keys = torch.stack(
        [domain.encoder(state[:, u]) for u, domain in enumerate(domains)], dim=1
    )
    values = aggregator.values.unsqueeze(0).expand(batch_size, -1, -1)
    reference = F.scaled_dot_product_attention(
        queries.unsqueeze(1), keys.unsqueeze(1), values.unsqueeze(1)
    ).squeeze(1)

    # CoINA: broadcast queries, collect scalar logits, aggregate at the receiver.
    logits = torch.stack(
        [domain(queries, state[:, u]) for u, domain in enumerate(domains)], dim=-1
    )
    distributed = aggregator(logits)

    # Numerical equality, allowing for floating-point rounding.
    tol = 1e-10 if dtype == torch.float64 else 2e-6
    torch.testing.assert_close(distributed, reference, rtol=tol, atol=tol)

    # Compare gradients using the same parameters and upstream gradient.
    parameters = (
        tuple(query_encoder.parameters())
        + tuple(domains.parameters())
        + tuple(aggregator.parameters())
    )
    upstream = torch.randn_like(distributed)
    ref_grad = torch.autograd.grad(
        reference, parameters, grad_outputs=upstream, retain_graph=True
    )
    dist_grad = torch.autograd.grad(
        distributed, parameters, grad_outputs=upstream
    )
    for a, b in zip(ref_grad, dist_grad):
        torch.testing.assert_close(a, b, rtol=tol * 10, atol=tol * 10)

    error = (distributed - reference).abs()
    gradient_error = max((a - b).abs().max().item() for a, b in zip(ref_grad, dist_grad))
    print(f"{dtype}: PASS")
    print(f"  max output error  = {error.max().item():.10e}")
    print(f"  mean output error = {error.mean().item():.10e}")
    print(f"  max gradient error= {gradient_error:.10e}")


def test_float32() -> None:
    run(torch.float32)


def test_float64() -> None:
    run(torch.float64)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_float32()
    test_float64()
