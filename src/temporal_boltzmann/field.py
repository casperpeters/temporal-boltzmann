"""Mean-field recurrent temporal deep field readout, after Lei & Todorovic (2016)."""

import torch
from torch import nn
from torch.nn import functional as F

from .core import RTRBM, positive


class RTDFHead(nn.Module):
    """RTDF-style label refinement over supplied unary logits [B,T,pixels,classes].

    patch_ids maps each pixel to a single patch. Optional affinities [B,T,P,P]
    set the strengths of incoming pairwise messages. Use small grids; these
    matrices are dense. No image backbone or optical flow is required.
    """

    def __init__(self, patch_ids, n_classes, n_hidden, *, iterations=3, device=None):
        super().__init__()
        groups = torch.as_tensor(patch_ids, device=device)
        if groups.ndim != 1 or not groups.numel() or groups.dtype not in (torch.int32, torch.int64):
            raise ValueError("need one integer patch id per pixel")
        ids, counts = groups.unique(return_counts=True)
        if not torch.equal(ids, torch.arange(len(ids), device=ids.device)):
            raise ValueError("patch ids must be consecutive and start at zero")
        self.register_buffer("patch", groups.long().clone())
        self.register_buffer("counts", counts)
        self.iterations = positive(iterations, "iterations")
        self.n_classes = positive(n_classes, "n_classes")
        self.temporal = RTRBM(len(ids) * n_classes, n_hidden, device=groups.device)
        self.pairwise = nn.Parameter(self.temporal.W.new_zeros(n_classes, n_classes))

    def _hidden(self, q, prior):
        means = q.new_zeros(len(q), len(self.counts), self.n_classes)
        means.index_add_(1, self.patch, q)
        patches = (means / self.counts[:, None]).flatten(1)
        return (prior + patches @ self.temporal.W.T).sigmoid()

    def forward(self, unary, affinity=None):
        """Refine each frame; pass only the last posterior to the next frame."""
        p = len(self.patch)
        if unary.ndim != 4 or not unary.numel() or unary.shape[2:] != (p, self.n_classes):
            raise ValueError("expected nonempty [batch,time,pixels,classes]")
        if affinity is not None and affinity.shape != (*unary.shape[:2], p, p):
            raise ValueError("expected [batch,time,pixels,pixels]")
        for data in (unary, affinity):
            if data is not None and (
                data.device != self.pairwise.device
                or data.dtype != self.pairwise.dtype
                or not data.isfinite().all()
            ):
                raise ValueError("inputs must be finite and match device and dtype")
        layer = self.temporal
        prior = layer.b_init
        result = []
        for t, x in enumerate(unary.unbind(1)):
            q = x.softmax(-1)
            h = self._hidden(q, prior)
            if affinity is not None:
                edges = affinity[:, t]
                edges = edges - edges.diagonal(dim1=1, dim2=2).diag_embed()
            for _ in range(self.iterations):
                patches = (layer.a + h @ layer.W).reshape(len(x), -1, self.n_classes)
                scores = x + patches[:, self.patch]
                if affinity is not None:
                    scores = scores + (edges @ q) @ self.pairwise.T
                q = scores.softmax(-1)
                h = self._hidden(q, prior)
            result.append(scores)
            prior = layer.b + h @ layer.U.T
        return torch.stack(result, 1)

    def loss(self, unary, y, affinity=None):
        """Cross entropy through unrolled updates; labels [B,T,P]."""
        if (
            y.shape != unary.shape[:-1]
            or y.dtype != torch.long
            or y.device != unary.device
            or ((y < 0) | (y >= self.n_classes)).any()
        ):
            raise ValueError("expected valid integer class indices for every pixel")
        return F.cross_entropy(self(unary, affinity).flatten(0, 2), y.flatten())
