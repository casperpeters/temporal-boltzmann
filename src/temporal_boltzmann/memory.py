"""History-to-bias maps. All running state lives in a single sequence pass."""

import torch
from torch import nn


class BlockGraph(nn.Module):
    """One directed graph shared by W and all U lags; rows are targets."""

    def __init__(self, v, h, vg, hg, graph):
        super().__init__()
        groups = min(h, v)
        if (vg is None) != (hg is None):
            raise ValueError("supply both group vectors")
        if vg is None:
            vg = torch.arange(v) * groups // v
            hg = torch.arange(h) * groups // h
        for name, val, n in [("vg", vg, v), ("hg", hg, h)]:
            x = torch.as_tensor(val)
            if x.shape != (n,) or x.dtype not in (torch.int32, torch.int64):
                raise ValueError("need one integer group per unit")
            if name == "vg":
                groups = x.unique().numel()
            if not torch.equal(x.unique(), torch.arange(groups, device=x.device)):
                raise ValueError("both group vectors must cover the same consecutive IDs from zero")
            self.register_buffer(name, x.long().clone())
        if graph is None:
            self.logits = nn.Parameter(torch.zeros(groups, groups))
            self.register_buffer("eye", torch.eye(groups))
        else:
            fixed = torch.as_tensor(graph)
            if fixed.shape != (groups, groups) or not ((fixed == 0) | (fixed == 1)).all():
                raise ValueError("graph must be binary, square and match the groups")
            self.register_buffer("fixed", fixed.detach().clone().float())

    def forward(self):
        if hasattr(self, "fixed"):
            return self.fixed
        return self.eye + (1 - self.eye) * self.logits.sigmoid()

    def penalty(self):
        if hasattr(self, "fixed"):
            return self.fixed.new_zeros(())
        return ((self.logits + 3).abs() * (1 - self.eye)).sum()

    def masks(self):
        a = self()
        return a[self.hg[:, None], self.vg], a[self.hg[:, None], self.hg]


class Memory(nn.Module):
    def __init__(self, v, h, kind, lags, vg, hg, graph, memory_size):
        super().__init__()
        self.kind = kind
        self.lags = tuple(lags)
        if kind not in (
            "observed",
            "linear",
            "none",
            "diagonal",
            "multilag",
            "structured",
            "lstm",
            "attention",
            "rnn",
        ):
            raise ValueError("unknown recurrence")
        if (
            not self.lags
            or any(type(d) is not int or d <= 0 for d in self.lags)
            or len(set(self.lags)) != len(self.lags)
        ):
            raise ValueError("temporal_lags must be distinct positive integers")
        if kind in ("none", "rnn") and self.lags != (1,):
            raise ValueError("no lag bank for this recurrence")
        if kind == "multilag" and len(self.lags) < 2:
            raise ValueError("specify at least two temporal_lags")
        if kind == "structured":
            self.graph = BlockGraph(v, h, vg, hg, graph)
        elif any(x is not None for x in (vg, hg, graph)):
            raise ValueError("graph requires structured recurrence")
        if memory_size is not None and (
            kind not in ("rnn", "lstm") or type(memory_size) is not int or memory_size < 1
        ):
            raise ValueError("memory_size is a positive integer for rnn or lstm only")
        size = memory_size or h
        if kind in ("lstm", "rnn"):
            self.cell = (nn.LSTMCell if kind == "lstm" else nn.RNNCell)(v, size)
            self.to_hidden = nn.Linear(size, h, bias=False)
            if kind == "rnn":
                self.to_visible = nn.Linear(size, v, bias=False)
        if kind == "observed":
            self.frame_maps = nn.ModuleList(nn.Linear(v, v + h, bias=False) for _ in self.lags)
        if kind == "attention":
            self.attention = nn.Linear(h, 1, bias=False)

    def weights(self, w, u):
        if self.kind == "structured":
            mw, mu = self.graph.masks()
            return w * mw, u * mu
        if self.kind == "diagonal":
            u = u.diagonal(dim1=-2, dim2=-1).diag_embed()
        return w, u

    def biases(self, means, state, u, a, b):
        if self.kind == "rnn":
            return a + self.to_visible(state), b + self.to_hidden(state)
        if self.kind == "none":
            return a, b
        if self.kind == "observed":
            for d, projection in zip(self.lags, self.frame_maps):
                if len(state) >= d:
                    da, db = projection(state[-d]).split([a.size(-1), b.size(-1)], -1)
                    a = a + da
                    b = b + db
            return a, b
        for lag, weight in zip(self.lags, u.unsqueeze(0) if u.ndim == 2 else u):
            if len(means) >= lag:
                b = b + means[-lag] @ weight.T
        if self.kind == "lstm":
            b = b + self.to_hidden(state[0])
        if self.kind == "attention":
            history = torch.stack(means, 1)
            b = b + (self.attention(history).softmax(1) * history).sum(1)
        return a, b

    def advance(self, frame, state):
        if self.kind == "observed":
            return ((state or ()) + (frame,))[-max(self.lags) :]
        if self.kind in ("rnn", "lstm"):
            return self.cell(frame, state)
        return None
