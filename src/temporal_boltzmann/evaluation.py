"""Small diagnostics, not substitutes for dataset-specific model validation."""

import torch

from .core import positive


def synthetic_chain(batch_size, steps, width, *, seed=0, flip=0.1):
    """Independent sequences of rotating noisy bits. A private CPU generator isolates data RNG."""
    if not 0 <= flip <= 1:
        raise ValueError("invalid flip probability")
    shape = (positive(batch_size, "batch_size"), positive(width, "width"))
    rng = torch.Generator().manual_seed(seed)
    frames = [torch.rand(shape, generator=rng) < 0.5]
    for _ in range(positive(steps, "steps") - 1):
        frames.append(frames[-1].roll(1, -1) ^ (torch.rand(shape, generator=rng) < flip))
    return torch.stack(frames, 1).float()


def lagged_moment(x, lag=1):
    """Uncentered E[x(t) x(t+lag)^T]. Subset channels first for large populations."""
    if x.ndim != 3 or not x.numel() or type(lag) is not int or not 0 <= lag < x.size(1):
        raise ValueError("expected (batch,time,features) and 0 <= lag < time")
    if not x.is_complex() and x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    left = x[:, : x.size(1) - lag].flatten(0, 1)
    right = x[:, lag:].flatten(0, 1)
    return left.T @ right / len(left)


@torch.no_grad()
def score_forecast(model, x, *, prefix, draws=16, k=10, **kwargs):
    """Per-horizon MSE of the Monte Carlo predictive mean. No suffix teacher forcing."""
    if x.ndim != 3 or positive(prefix, "prefix") >= x.size(1):
        raise ValueError("need prefix and suffix")
    avg = torch.zeros_like(x[:, prefix:])
    for _ in range(positive(draws, "draws")):
        avg += model.forecast(x[:, :prefix], x.size(1) - prefix, k=k, **kwargs)
    return (avg / draws - x[:, prefix:]).square().mean((0, 2))
