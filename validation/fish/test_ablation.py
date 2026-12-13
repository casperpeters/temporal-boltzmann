import torch

from .ablation import build, horizon
from .predict import predict


def test_frozen_continuous_law_and_causal_forecast():
    x = torch.randint(2, (10, 10, 6)).float()
    m = build(x, 10, "linear", False, epochs=1)
    assert all(not p.requires_grad and not torch.count_nonzero(p) for p in m.units.law.parameters())
    s, l = predict(m, x, {})
    torch.manual_seed(0)
    p = horizon(m, x[:, :6], 4, draws=8)
    assert p.shape == (10, 4, 6)
    torch.testing.assert_close(p[:, 0], l[:, 6].exp() @ s, atol=2e-6, rtol=2e-6)
    assert torch.isfinite(p).all()
    assert any(
        p.abs().max().item() > 0
        for p in build(x, 10, "diagonal", True, epochs=1).units.law.parameters()
    )
