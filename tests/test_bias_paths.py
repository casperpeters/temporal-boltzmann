import torch

from temporal_boltzmann.core import RTRBM
from temporal_boltzmann.models import CRBM, EchoStateCRBM


def test_untouched_first_visible_bias_then_feedback():
    m = RTRBM(3, 4, visible_feedback=True)
    x = torch.rand(2, 5, 3).round()
    t = m._run(x)
    torch.testing.assert_close(t.visible_bias[:, 0], m.a.expand(2, -1))
    torch.testing.assert_close(t.visible_bias[:, 1:], m.a + t.means[:, :-1] @ m.A.T)
    m.fit(x)
    assert m.A.grad.abs().max() > 0


def test_visible_window_is_not_hidden_recurrence():
    m = CRBM(3, 4, temporal_lags=(1, 3))
    v = torch.rand(6, 5, 3).round()
    v2 = v.clone()
    v2[:, 0] = 1 - v2[:, 0]
    r = m(v)
    r2 = m(v2)
    torch.testing.assert_close(r[:, 2], r2[:, 2])
    assert not torch.allclose(r[:, 3], r2[:, 3])
    m.fit(v, method="exact")
    assert m.sample(2, 4).shape == (2, 4, 3)


def test_reservoir_is_frozen():
    m = EchoStateCRBM(3, 4, memory_size=6)
    v = torch.rand(6, 5, 3).round()
    p = m.memory.cell.weight_hh
    assert not p.requires_grad
    assert torch.linalg.eigvals(p).abs().max() <= 0.951
    old = p.clone()
    out = m(v)
    m.fit(v, epochs=2)
    assert torch.equal(p, old) and not torch.equal(out, m(v))
    torch.testing.assert_close(m(v[:, :2]), m(v)[:, :2])
