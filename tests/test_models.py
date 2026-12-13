import pytest
import torch

from temporal_boltzmann.models import (
    LSTMRTRBM,
    RBM,
    RNNRBM,
    RTGBRBM,
    RTMRBM,
    SRTRBM,
    SSRTRBM,
    SSSRTRBM,
    GaussianRTRBM,
    TransferRTRBM,
    VarianceGaussianRTRBM,
)


@pytest.mark.parametrize(
    "cls", [RBM, SRTRBM, SSRTRBM, SSSRTRBM, GaussianRTRBM, VarianceGaussianRTRBM, RNNRBM, LSTMRTRBM]
)
def test_fit_and_generate_named_models(cls):
    torch.manual_seed(21)
    m = cls(4, 3)
    v = torch.rand(6, 5, 4).round()
    before = m.W.clone()
    m.fit(v, epochs=2, method="cd", k=3, batch_size=4)
    assert not torch.equal(before, m.W)
    assert torch.isfinite(m.log_prob(v)).all() and torch.isfinite(m.sample(3, 5)).all()
    if cls in (SRTRBM, SSSRTRBM):
        assert m.memory.graph.logits.abs().sum() > 0


def test_multimodal_joint_and_conditional():
    m = RTMRBM((3, 4), 2)
    x, y = torch.rand(4, 5, 3).round(), torch.rand(4, 5, 4).round()
    joint = m.pack(x, y)
    torch.testing.assert_close(m(joint), m(torch.cat((x, y), -1)))
    m.fit(joint)
    observed, generated = m.complete(x, None, k=4)
    assert torch.equal(observed, x) and generated.shape == y.shape
    assert m.W.grad[:, :3].abs().sum() > 0 and m.W.grad[:, 3:].abs().sum() > 0
    with pytest.raises(ValueError):
        m.complete(None, None)
    with pytest.raises(ValueError):
        m.pack(y, x)


def test_rule_probability_signs_and_pruning():
    m = RTGBRBM(2, 2).double()
    v = torch.rand(4, 3, 2, dtype=torch.double)
    m.fit(v)
    with torch.no_grad():
        m.U.copy_(torch.tensor([[2.0, -1.0], [-3.0, 0.0]]))
    pos, p = m.rules()
    assert pos.tolist() == [[True, False], [False, True]]
    torch.testing.assert_close(p, torch.tensor([1.0, -3.0], dtype=v.dtype).sigmoid())
    assert m.rule_forecast(v, 3).shape == (4, 3, 2)
    sub = m.pruned(1)
    torch.testing.assert_close(sub.W, m.W[:1])
    torch.testing.assert_close(sub.U, m.U[:1, :1])
    assert sub(v).shape == (4, 3, 1)


def test_transfer_detached_and_freezable():
    source = RBM(4, 3)
    m = TransferRTRBM(source.W)
    assert m.W.data_ptr() != source.W.data_ptr()
    assert torch.equal(m.W, source.W)
    m.fit(torch.rand(6, 5, 4).round(), epochs=2, w_lr_scale=0)
    assert torch.equal(m.W, source.W) and m.U.grad.abs().max() > 0
