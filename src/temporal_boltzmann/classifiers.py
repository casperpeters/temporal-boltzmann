"""Discriminative temporal RBMs and a sequence-level attention classifier."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _check_sizes(*sizes: int) -> None:
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("each dimension must be a positive integer")


def _check_input(x: Tensor, reference: Tensor, n_visible: int | None = None) -> None:
    if x.ndim != 3 or not x.numel() or (n_visible is not None and x.size(-1) != n_visible):
        raise ValueError("expected a nonempty (batch, time, n_visible) tensor")
    if x.dtype != reference.dtype or x.device != reference.device or not x.isfinite().all():
        raise ValueError("inputs must be finite and match model dtype and device")


def _check_labels(labels: Tensor, x: Tensor, n_classes: int, *, sequence: bool = False) -> None:
    shape = x.shape[:1] if sequence else x.shape[:2]
    if labels.shape != shape or labels.dtype != torch.long or labels.device != x.device:
        raise ValueError(f"labels must have shape {tuple(shape)} and dtype long on {x.device}")
    if ((labels < 0) | (labels >= n_classes)).any():
        raise ValueError(f"labels must lie in [0, {n_classes})")


class SCRBM(nn.Module):
    """Sequence classification RBM (Tran et al., 2020, Sec. III)."""

    def __init__(self, n_visible: int, n_hidden: int, n_classes: int, *, device=None) -> None:
        super().__init__()
        _check_sizes(n_visible, n_hidden, n_classes)
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.input = nn.Linear(n_visible, n_hidden, device=device)
        self.recurrent = nn.Linear(n_hidden, n_hidden, bias=False, device=device)
        self.class_weight = nn.Parameter(torch.empty(n_classes, n_hidden, device=device))
        nn.init.xavier_uniform_(self.class_weight)
        self.class_bias = nn.Parameter(torch.zeros(n_classes, device=device))
        self.cell_gates: nn.Linear | None = None
        self.gate = "output"

    def _initial_state(self, x: Tensor) -> Tensor:
        return x.new_zeros(x.size(0), self.n_hidden)

    def _label_bias(self, h: Tensor) -> Tensor:
        return self.class_bias

    def forward(self, x: Tensor, labels: Tensor | None = None) -> Tensor:
        """Return [B,T,C] logits for observations x [B,T,V].

        Use earlier predicted distributions for feedback unless labels [B,T]
        are supplied. A label can only affect the logits at later steps.
        """
        _check_input(x, self.class_weight, self.n_visible)
        teacher = None
        if labels is not None:
            _check_labels(labels, x, self.n_classes)
            teacher = F.embedding(labels[:, :-1], self.class_weight)
        h = self._initial_state(x)
        cell = torch.zeros_like(h)
        logits = []
        for t, observation in enumerate(self.input(x).unbind(1)):
            field = observation + self.recurrent(h)
            scores = self._label_bias(h) + F.softplus(field[:, None] + self.class_weight).sum(-1)
            logits.append(scores)
            if t + 1 == x.size(1):
                break  # Only subsequent scores need this step's state.

            # Feed the class field into the sigmoid, not a mixture of sigmoids.
            feedback = scores.softmax(-1) @ self.class_weight if teacher is None else teacher[:, t]
            output = torch.sigmoid(field + feedback)
            if self.cell_gates is not None:
                gates = self.cell_gates(torch.cat((x[:, t], h), dim=-1))
                i, f, candidate = gates.chunk(3, dim=-1)
                # Eqs. (18), (22): the candidate is affine, not tanh-squashed.
                input_gate = i.sigmoid()
                if self.gate == "input":
                    input_gate, output = output, input_gate
                cell = f.sigmoid() * cell + input_gate * candidate
                output = output * cell.tanh()
            h = output
        return torch.stack(logits, dim=1)

    def loss(self, x: Tensor, y: Tensor) -> Tensor:
        """Mean teacher-forced cross-entropy for integer class indices y [B,T]."""
        logits = self(x, labels=y)
        return F.cross_entropy(logits.transpose(1, 2), y)


class RTDRBM(SCRBM):
    """RTDRBM with hidden-to-class recurrence (Tran et al., 2017, Sec. 3)."""

    def __init__(self, n_visible: int, n_hidden: int, n_classes: int, *, device=None) -> None:
        super().__init__(n_visible, n_hidden, n_classes, device=device)
        self.initial_hidden = nn.Parameter(torch.zeros(n_hidden, device=device))
        self.hidden_to_class = nn.Linear(n_hidden, n_classes, bias=False, device=device)

    def _initial_state(self, x: Tensor) -> Tensor:
        return self.initial_hidden.expand(x.size(0), -1)

    def _label_bias(self, h: Tensor) -> Tensor:
        return self.class_bias + self.hidden_to_class(h)


class GatedSCRBM(SCRBM):
    """Output- or input-gated SCRBM (Tran et al., 2020, Eqs. 15–27)."""

    def __init__(
        self, n_visible: int, n_hidden: int, n_classes: int, *, gate="output", device=None
    ) -> None:
        super().__init__(n_visible, n_hidden, n_classes, device=device)
        if gate not in ("input", "output"):
            raise ValueError("gate must be input or output")
        self.gate = gate
        self.cell_gates = nn.Linear(n_visible + n_hidden, 3 * n_hidden, device=device)


class ARTRBM(nn.Module):
    """Attention over an encoder's [B,T,H] posterior means; inspired by Zhang et al. (2018)."""

    def __init__(
        self,
        encoder: nn.Module,
        n_hidden: int,
        n_classes: int,
        *,
        projection_bias=True,
        device=None,
    ) -> None:
        super().__init__()
        _check_sizes(n_hidden, n_classes)
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.encoder = encoder if device is None else encoder.to(device=device)
        self.attention_projection = nn.Linear(
            n_hidden, n_hidden, bias=projection_bias, device=device
        )
        self.attention_score = nn.Linear(n_hidden, 1, bias=False, device=device)
        self.classifier = nn.Linear(n_hidden, n_classes, device=device)

    def _attend(self, x: Tensor) -> tuple[Tensor, Tensor]:
        _check_input(x, self.classifier.weight)
        h = self.encoder(x)
        if not isinstance(h, Tensor) or h.shape != (*x.shape[:2], self.n_hidden):
            raise ValueError("encoder must return a (batch, time, n_hidden) tensor")
        scores = self.attention_score(self.attention_projection(h).tanh())
        return h, scores.squeeze(-1).softmax(dim=1)

    def attention_weights(self, x: Tensor) -> Tensor:
        """Return [B,T] attention weights normalized over time."""
        return self._attend(x)[1]

    def forward(self, x: Tensor) -> Tensor:
        """Return one vector of class logits per sequence, shape [B,C]."""
        h, weights = self._attend(x)
        return self.classifier((weights.unsqueeze(-1) * h).sum(dim=1))

    def loss(self, x: Tensor, y: Tensor) -> Tensor:
        """Mean cross-entropy for integer class indices y [B]."""
        _check_labels(y, x, self.n_classes, sequence=True)
        return F.cross_entropy(self(x), y)
