"""Compare centralized cross-attention and CoINA on candidate selection.

All data are generated on the fly; no external dataset is required.
Both architectures use bias-free query and key projections and dot-product
scoring. The distinction is their state-dependent vs. state-independent values.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from coina import DomainScorer, LogitAggregator

# The settings used in the included ten-seed experimental results.
DOMAINS, KEY_BITS, DISTRACTORS, QUERIES = 8, 20, 8, 2
CLASSES = DOMAINS
INPUT_DIM = KEY_BITS + DISTRACTORS
FLIP = 0.22


def batch(generator: torch.Generator, query_generator: torch.Generator, count: int):
    """Return queries (B, N, 28), private states (B, 8, 28), targets (B, N)."""
    keys = torch.randint(
        0, 2, (count, DOMAINS, KEY_BITS), generator=generator
    ).float() * 2 - 1
    private_distractors = torch.randint(
        DISTRACTORS, (count, DOMAINS), generator=generator
    )
    targets = torch.randint(DOMAINS, (count, QUERIES), generator=generator)
    selected_keys = keys.gather(
        1, targets.unsqueeze(-1).expand(-1, -1, KEY_BITS)
    )
    noise = torch.rand(count, QUERIES, KEY_BITS, generator=generator) < FLIP
    queries = selected_keys * torch.where(noise, -1., 1.)
    # An independent stream adds query-side nuisance features without changing
    # the underlying key/target/noise sequence.
    query_distractors = torch.randint(
        DISTRACTORS, (count, QUERIES), generator=query_generator
    )
    queries = torch.cat(
        (queries, F.one_hot(query_distractors, DISTRACTORS).float()), dim=-1
    )
    states = torch.cat(
        (keys, F.one_hot(private_distractors, DISTRACTORS).float()), dim=-1
    )
    return queries, states, targets


def key_encoder(dim: int) -> nn.Module:
    """Bias-free, independent key encoder used on both sides of the comparison."""
    return nn.Sequential(
        nn.Linear(INPUT_DIM, dim, bias=False),
        nn.ReLU(),
        nn.Linear(dim, dim, bias=False),
    )


def classification_head(dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, CLASSES))


class Standard(nn.Module):
    """Centralized, single-head dot-product attention with dynamic K and V."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(INPUT_DIM, dim, bias=False)
        self.keys = nn.ModuleList([key_encoder(dim) for _ in range(DOMAINS)])
        self.values = nn.ModuleList([
            nn.Linear(INPUT_DIM, dim) for _ in range(DOMAINS)
        ])
        self.head = classification_head(dim)

    def forward(self, x: Tensor, s: Tensor) -> Tensor:
        q = self.q(x)
        k = torch.stack([encoder(s[:, u]) for u, encoder in enumerate(self.keys)], dim=1)
        v = torch.stack([encoder(s[:, u]) for u, encoder in enumerate(self.values)], dim=1)
        context = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
        ).squeeze(1)
        return self.head(context)


class CoINA(nn.Module):
    """Three-party CoINA with local dot-product scorers and learnable static V."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(INPUT_DIM, dim, bias=False)
        self.domains = nn.ModuleList([
            DomainScorer(key_encoder(dim), dim) for _ in range(DOMAINS)
        ])
        self.aggregate = LogitAggregator(DOMAINS, dim)
        self.head = classification_head(dim)

    def forward(self, x: Tensor, s: Tensor) -> Tensor:
        # Party 1: the query provider.
        q = self.q(x)
        # Party 2: separate local computations; we simulate transport in-process.
        logits = torch.stack(
            [domain(q, s[:, u]) for u, domain in enumerate(self.domains)], dim=-1
        )
        # Party 3: receives only the scalar logits, not the states or keys.
        return self.head(self.aggregate(logits))


@torch.no_grad()
def evaluate(model: nn.Module, test: list) -> tuple[float, float]:
    model.eval()
    correct, total, loss = 0, 0, 0.0
    for x, s, y in test:
        z = model(x, s)
        correct += (z.argmax(-1) == y).sum().item()
        total += y.numel()
        loss += F.cross_entropy(
            z.reshape(-1, CLASSES), y.flatten(), reduction="sum"
        ).item()
    return correct / total, loss / total


def oracle(test: list) -> float:
    """Bayes-optimal selector under the known bit-flip generative model."""
    correct, total = 0, 0
    for x, s, y in test:
        keys = s[..., :KEY_BITS]
        distance = (x[:, :, None, :KEY_BITS] != keys[:, None, :, :]).sum(-1)
        weights = (distance.float() * math.log(FLIP / (1 - FLIP))).softmax(-1)
        correct += (weights.argmax(-1) == y).sum().item()
        total += y.numel()
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["standard", "coina", "both"], default="both")
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_run.csv"))
    args = parser.parse_args()
    if any(v <= 0 for v in [*args.widths, args.steps, args.batch_size, args.threads]):
        parser.error("widths, steps, batch-size and threads must be positive.")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique nonnegative integers.")
    if len(set(args.widths)) != len(args.widths):
        parser.error("widths must be unique.")
    torch.set_num_threads(args.threads)

    # Common held-out test set for every model, hidden width, and training seed.
    test_rng = torch.Generator().manual_seed(2027)
    query_test_rng = torch.Generator().manual_seed(3027)
    test = [batch(test_rng, query_test_rng, 256) for _ in range(32)]
    ceiling = oracle(test)
    print(
        f"Task: index; {DOMAINS} domains, {KEY_BITS} bits, "
        f"{DISTRACTORS} independent distractor features on each side, "
        f"{CLASSES} classes, flip p={FLIP}; chance={1/CLASSES:.3f}; "
        f"Bayes classifier={ceiling:.4f}; "
        f"test queries={sum(y.numel() for _, _, y in test)}",
        flush=True,
    )

    args.output.parent.mkdir(exist_ok=True, parents=True)
    models = ["standard", "coina"] if args.model == "both" else [args.model]
    fields = [
        "model", "width", "seed", "params", "steps", "batch_size",
        "test_accuracy", "test_loss", "seconds", "oracle_accuracy",
    ]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for dim in args.widths:
            for name in models:
                for seed in args.seeds:
                    # Identical random data streams for a given seed across models.
                    torch.manual_seed(seed)
                    rng = torch.Generator().manual_seed(10000 + seed)
                    query_rng = torch.Generator().manual_seed(20000 + seed)
                    model = Standard(dim) if name == "standard" else CoINA(dim)
                    params = sum(p.numel() for p in model.parameters())
                    optim = torch.optim.AdamW(
                        model.parameters(), lr=2e-3, weight_decay=1e-4
                    )
                    begin = time.monotonic()
                    model.train()
                    for step in range(1, args.steps + 1):
                        x, s, y = batch(rng, query_rng, args.batch_size)
                        pred = model(x, s)
                        loss = F.cross_entropy(pred.reshape(-1, CLASSES), y.flatten())
                        optim.zero_grad(set_to_none=True)
                        loss.backward()
                        optim.step()
                        if step % max(1, args.steps // 4) == 0:
                            print(
                                f"{name} h={dim} seed={seed} step={step} "
                                f"train_loss={loss.item():.4f}", flush=True
                            )
                    acc, loss = evaluate(model, test)
                    row = dict(
                        model=name, width=dim, seed=seed, params=params,
                        steps=args.steps, batch_size=args.batch_size,
                        test_accuracy=acc, test_loss=loss,
                        seconds=round(time.monotonic() - begin, 2),
                        oracle_accuracy=ceiling,
                    )
                    writer.writerow(row)
                    f.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
