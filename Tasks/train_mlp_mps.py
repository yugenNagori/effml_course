"""Train a self-attention classifier on synthetic data on CPU or Mac GPU."""

import argparse
from statistics import median
from time import perf_counter

import torch
from torch import nn


def make_dataset(size: int, generator: torch.Generator, device: torch.device):
    features = torch.randn(size, 8, generator=generator)
    # Products and squared terms give the model a nonlinear decision boundary.
    score = (
        features[:, 0] * features[:, 1]
        + 0.8 * features[:, 2].square()
        - 0.6 * features[:, 3]
        - 0.5
    )
    labels = (score > 0).long()
    return features.to(device), labels.to(device)


class AttentionBlock(nn.Module):
    def __init__(self, token_width: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(token_width, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(token_width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(tokens)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return tokens + attended


class AttentionClassifier(nn.Module):
    def __init__(self, num_features: int, attention_layers: int) -> None:
        super().__init__()
        token_width = 64
        hidden_width = 2048
        self.embed_feature = nn.Linear(1, token_width)
        self.feature_embeddings = nn.Parameter(torch.randn(num_features, token_width) * 0.02)
        self.attention_blocks = nn.ModuleList(
            AttentionBlock(token_width) for _ in range(attention_layers)
        )
        self.output_norm = nn.LayerNorm(token_width)
        self.classifier = nn.Sequential(
            nn.Linear(num_features * token_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.embed_feature(features.unsqueeze(-1)) + self.feature_embeddings
        for block in self.attention_blocks:
            tokens = block(tokens)
        return self.classifier(self.output_norm(tokens).flatten(start_dim=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "gpu"),
        default="mps",
        help="Training device (default: mps). gpu is an alias for mps.",
    )
    parser.add_argument(
        "--attention-layers", type=int, default=8, help="Number of attention blocks (default: 8)."
    )
    args = parser.parse_args()
    if args.attention_layers < 1:
        parser.error("--attention-layers must be at least 1")
    device = torch.device("mps" if args.device == "gpu" else args.device)
    use_mps = device.type == "mps"
    if use_mps and not torch.backends.mps.is_available():
        raise SystemExit("PyTorch MPS is unavailable. Run on a Mac with Metal GPU access.")
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    train_x, train_y = make_dataset(4096, generator, device)
    val_x, val_y = make_dataset(1024, generator, device)

    model = AttentionClassifier(train_x.shape[1], args.attention_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    batch_size = 1024
    epochs = 20
    epoch_times: list[float] = []

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Device: {device} | Attention layers: {args.attention_layers} | "
        f"Parameters: {parameter_count:,} | Batch: {batch_size} | "
        f"Train: {len(train_x)} | Validation: {len(val_x)}"
    )
    for epoch in range(1, epochs + 1):
        model.train()
        if use_mps:
            torch.mps.synchronize()
        start = perf_counter()
        epoch_loss = torch.zeros((), device=device)
        indices = torch.randperm(len(train_x), device=device)
        for batch in indices.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * batch.numel()
        if use_mps:
            torch.mps.synchronize()
        train_time = perf_counter() - start
        epoch_times.append(train_time)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = criterion(val_logits, val_y).item()
            val_accuracy = (val_logits.argmax(dim=1) == val_y).float().mean().item()
        train_loss = epoch_loss.item() / len(train_x)
        print(
            f"Epoch {epoch:02d}/{epochs} | train loss {train_loss:.3f} | "
            f"val loss {val_loss:.3f} | val accuracy {val_accuracy:.1%} | "
            f"train {train_time:.3f}s | {len(train_x) / train_time:,.0f} samples/s"
        )

    total_train_time = sum(epoch_times)
    total_samples = epochs * len(train_x)
    print(
        f"Training total: {total_train_time:.3f}s | "
        f"{total_samples / total_train_time:,.0f} samples/s (excluding validation)"
    )
    steady_epoch = median(epoch_times[1:])
    print(
        f"Median training epoch after first: {steady_epoch:.3f}s | "
        f"{len(train_x) / steady_epoch:,.0f} samples/s"
    )


if __name__ == "__main__":
    main()
