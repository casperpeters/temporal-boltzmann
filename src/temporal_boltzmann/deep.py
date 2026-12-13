"""Greedy, adaptive and denoising recurrent stacks."""

import torch
from torch import nn
from torch.nn import functional as F

from .core import RTRBM, positive
from .models import RNNRBM, RTVarianceGaussianRBM


class RTDBN(nn.Module):
    """Train successive temporal layers on the preceding posterior probabilities."""

    def __init__(
        self,
        n_visible,
        widths,
        *,
        visible="bernoulli",
        learn_variance=False,
        device=None,
        recurrence="linear",
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for n in widths:
            if visible == "variance_gaussian" and (recurrence != "linear" or learn_variance):
                raise ValueError(
                    "variance_gaussian specifies learned variance and linear recurrence"
                )
            self.layers.append(
                RTVarianceGaussianRBM(n_visible, n, device=device)
                if visible == "variance_gaussian"
                else RTRBM(
                    n_visible,
                    n,
                    visible=visible,
                    learn_variance=learn_variance,
                    device=device,
                    recurrence=recurrence,
                )
            )
            n_visible = n
            visible = "bernoulli"
            learn_variance = False
        if not self.layers:
            raise ValueError("need at least one layer")

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def encode(self, x):
        return self(x).mean(1)

    def reconstruct(self, x):
        traces = []
        for layer in self.layers:
            tr = layer._run(x)
            traces.append(tr)
            x = tr.means
        for layer, tr in zip(reversed(self.layers), reversed(traces)):
            x = layer.units.visible_mean(x, tr.weights, tr.visible_bias)
        return x

    def fit(self, x, **kwargs):
        if len(self.layers) > 1 and kwargs.get("method") == "exact":
            raise ValueError("upper layers receive probabilities: use cd or pcd")
        history = []
        for layer in self.layers:
            history.append(layer.fit(x, **kwargs))
            with torch.no_grad():
                x = layer(x)
        return history


class AdaptiveRTDBN(RTDBN):
    """Adaptive RNN-RBM stack: one top-layer structural decision per adapt call."""

    def __init__(self, n_visible, widths, *, memory_sizes=None, device=None):
        super().__init__(n_visible, widths, recurrence="rnn", device=device)
        if memory_sizes is not None:
            if len(memory_sizes) != len(self.layers):
                raise ValueError("one memory size per layer")
            for i, size in enumerate(memory_sizes):
                layer = self.layers[i]
                if layer.n_hidden != size:
                    self.layers[i] = RNNRBM(
                        layer.n_visible, layer.n_hidden, memory_size=size, device=device
                    )

    def config(self):
        """Current constructor arguments, to save alongside state_dict after adaptation."""
        return {
            "n_visible": self.layers[0].n_visible,
            "widths": [m.n_hidden for m in self.layers],
            "memory_sizes": [m.memory.cell.hidden_size for m in self.layers],
        }

    @torch.no_grad()
    def _resize(self, indices, split):
        old = self.layers[-1]
        # Memory is untied: do not resize the recurrent cell when splitting a feature.
        new = RNNRBM(old.n_visible, len(indices), memory_size=old.memory.cell.hidden_size).to(old.W)
        new.memory.cell.load_state_dict(old.memory.cell.state_dict())
        new.memory.to_visible.load_state_dict(old.memory.to_visible.state_dict())
        new.memory.to_hidden.weight.copy_(old.memory.to_hidden.weight[indices])
        new.a.copy_(old.a)
        new.W.copy_(old.W[indices])
        new.b.copy_(old.b[indices])
        new.b_init.copy_(old.b_init[indices])
        if split:
            new.W[-1].add_(0.01 * torch.randn_like(new.W[-1]))
        self.layers[-1] = new

    def adapt(
        self,
        x,
        *,
        epochs=1,
        lr=0.001,
        split_threshold=float("inf"),
        prune_threshold=0.0,
        depth_change=float("inf"),
        depth_error=float("inf"),
        max_layers=4,
    ):
        """Fit the top, prune inactive features, split a drifting one, then optionally grow.

        Use fit() first to pretrain lower layers. Rebuild external optimizers after growth.
        """
        if not 0 <= prune_threshold <= 1:
            raise ValueError("invalid activity threshold")
        positive(max_layers, "max_layers")
        with torch.no_grad():
            for layer in self.layers[:-1]:
                x = layer(x)
        top = self.layers[-1]
        w0 = top.W.detach().clone()
        b0 = top.b.detach().clone()
        top.fit(x, epochs=epochs, lr=lr)
        with torch.no_grad():
            drift = (top.W - w0).norm(dim=1) * (top.b - b0).abs()
            active = top(x).mean((0, 1))
            keep = torch.where(active >= prune_threshold)[0]
            if not len(keep):
                keep = active.argmax().reshape(1)
            pruned = top.n_hidden - len(keep)
            idx = keep[drift[keep].argmax()]
            split = bool(drift[idx] > split_threshold)
            if split:
                keep = torch.cat([keep, idx.reshape(1)])
            if split or pruned:
                self._resize(keep, split)
            top = self.layers[-1]
            err = F.mse_loss(top.reconstruct(x), x).item()
            grow = (
                len(self.layers) < max_layers
                and drift.sum().item() > depth_change
                and err > depth_error
            )
            if grow:
                self.layers.append(RNNRBM(top.n_hidden, top.n_hidden).to(x))
                inputs = top(x)
        if grow:
            self.layers[-1].fit(inputs, epochs=epochs, lr=lr)
        return {
            "pruned": pruned,
            "split": split,
            "added_layer": grow,
            "error": err,
            "drift": drift.sum().item(),
        }


class DenoisingRTDBN(RTDBN):
    """Experimental masked-input fine-tuning with clean targets and tied decoders."""

    def denoise_fit(self, x, *, epochs=1, lr=0.001, corruption=0.2):
        if not 0 < lr < float("inf"):
            raise ValueError("invalid learning rate")
        if not 0 <= corruption < 1:
            raise ValueError("corruption must be in [0,1)")
        self.layers[0]._check(x)
        x = x.detach()
        self.train()
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        losses = []
        for _ in range(positive(epochs, "epochs")):
            opt.zero_grad(set_to_none=True)
            noisy = x.masked_fill(torch.rand_like(x) < corruption, 0.0)
            loss = F.mse_loss(self.reconstruct(noisy), x)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            for layer in self.layers:
                layer._project_parameters()
            losses.append(loss.item())
        return losses
