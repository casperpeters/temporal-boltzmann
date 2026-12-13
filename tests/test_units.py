import math

import pytest
import torch

from temporal_boltzmann.core import RTRBM


@pytest.mark.parametrize(
    "hidden,learn", [("bernoulli", False), ("bernoulli", True), ("spike_slab", False)]
)
def test_normalized_density_and_gradient(hidden, learn):
    m = RTRBM(1, 2, visible="gaussian", hidden=hidden, learn_variance=learn).double()
    with torch.no_grad():
        m.a.fill_(0.35)
        m.W.copy_(torch.tensor([[0.3], [-0.4]]))
        m.b_init.fill_(-0.18)
    t = torch.linspace(-12, 12, 2401, dtype=torch.double)
    mass = torch.trapezoid(m.log_prob(t[:, None, None]).exp(), t)
    torch.testing.assert_close(mass, torch.ones_like(mass), atol=1e-8, rtol=0)
    mass.backward()
    for p in m.parameters():
        if p.grad is not None:
            assert p.grad.abs().max() < 1e-6
    x = torch.randn(6, 4, 1, dtype=torch.double)
    before = [p.clone() for p in m.units.parameters()]
    m.fit(x, batch_size=4, method="pcd", epochs=2)
    for p, q in zip(before, m.units.parameters()):
        assert not torch.equal(p, q)
    assert torch.isfinite(m.sample(3, 5)).all()
    assert m.reconstruct(x).shape == x.shape


def test_spike_posterior_depends_on_quadratic_not_only_linear_field():
    m = RTRBM(2, 1, hidden="spike_slab", visible="gaussian")
    x = torch.tensor([[[1.0, -2.0]]])
    s = m.units
    w = m.W
    v = x[:, 0]
    f = v @ w.T
    logits = m.b_init + f * s.mu + 0.5 * f.square() / s.alpha - 0.5 * v.square() @ s.phi(w).T
    torch.testing.assert_close(m(x)[:, 0], logits.sigmoid())
    with torch.no_grad():
        m.W.fill_(50.0)
    assert (
        torch.linalg.eigvalsh(torch.diag(s.precision + s.phi(w)[0]) - w.T @ w / s.alpha).min() > 0
    )


def test_gaussian_reference_and_invalid_families():
    m = RTRBM(1, 1, visible="gaussian")
    m.W.data.zero_()
    m.a.data.fill_(2.0)
    assert m.log_prob(torch.ones(1, 1, 1)).item() == pytest.approx(
        -0.5 - 0.5 * math.log(2 * math.pi)
    )
    for kw in [
        {"visible": "bad"},
        {"hidden": "bad"},
        {"learn_variance": True},
        {"hidden": "spike_slab"},
        {"hidden": "drelu", "visible": "gaussian"},
    ]:
        with pytest.raises(ValueError):
            RTRBM(2, 3, **kw)
