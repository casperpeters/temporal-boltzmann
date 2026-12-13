import pytest
import torch

from temporal_boltzmann.deep import RTDBN
from temporal_boltzmann.models import RTVarianceGaussianRBM


def test_cho_parameterization_and_learnable_initial_state():
    m = RTVarianceGaussianRBM(2, 3).double()
    v = torch.randn(5, 3, 2, dtype=torch.double)
    with torch.no_grad():
        m.units.sigma.copy_(torch.tensor([0.6, 1.4]))
        m.h0.fill_(0.3)
        m.b.fill_(0.7)
    tr = m._run(v)
    expected = (m.b + m.U @ m.h0 + v[:, 0] / m.units.sigma.square() @ m.W.T).sigmoid()
    torch.testing.assert_close(tr.means[:, 0], expected)
    torch.testing.assert_close(m.reconstruct(v), m.a + m(v) @ m.W)
    m.loss(v, method="exact").backward()
    assert m.h0.grad.abs().max() > 0 and m.units.sigma.grad.abs().max() > 0


def test_phases_and_clamp():
    torch.manual_seed(55)
    m = RTVarianceGaussianRBM(1, 2)
    v = torch.randn(21, 5, 1) * 5
    before = m.W.clone()
    m.fit_staged(v, warmup=2, tune=0, lr=0.05)
    assert not torch.equal(before, m.W) and m.units.sigma.item() == 1
    history = m.fit_staged(v, warmup=0, tune=1, lr=200.0)
    assert len(history) == 1 and 0.1 <= m.units.sigma.item() <= 10.0 and m.units.sigma.item() != 1
    with pytest.raises(ValueError):
        m.fit_staged(v, warmup=-1)


def test_stack_with_movement_units():
    x = torch.randn(6, 5, 3)
    m = RTDBN(3, [4, 2], visible="variance_gaussian")
    assert isinstance(m.layers[0], RTVarianceGaussianRBM)
    m.layers[0].fit_staged(x, warmup=1, tune=1, lr=0.001)
    m.fit(x, epochs=1)
    assert m.encode(x).shape == (6, 2)


def test_staged_rejects_nonfinite_scales_before_updating():
    m = RTVarianceGaussianRBM(2, 2)
    with pytest.raises(ValueError):
        m.fit_staged(torch.rand(3, 3, 2), warmup=1, tune=0, temporal_scale=float("inf"))
