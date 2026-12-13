import pytest
import torch

from temporal_boltzmann.core import HDRBM


def test_covariate_interaction_and_no_future_information():
    m = HDRBM(2, 3, 1)
    x = torch.ones(2, 4, 2)
    c = torch.tensor([[0.0], [1.0]])
    with torch.no_grad():
        m.interaction.fill_(0.35)
    r = m(x, c)
    torch.testing.assert_close(r[0, 0], r[1, 0])
    assert not torch.allclose(r[0, 1], r[1, 1])
    torch.testing.assert_close(r[1, 1], (m.b + m.W @ x[1, 1] + (m.U + 0.35) @ r[1, 0]).sigmoid())
    m.loss(x, covariates=c, method="exact").backward()
    assert m.interaction.grad.abs().max() > 0
    for bad in (None, torch.ones(1, 1), torch.ones(2, 1, 1), torch.full_like(c, float("nan"))):
        with pytest.raises(ValueError):
            m(x, bad)


def test_categorical_exact_group_enumeration():
    m = HDRBM(5, 2, 2, categories=[2, 3])
    c = torch.eye(2).repeat(3, 1)
    x = torch.cat([torch.eye(2).repeat_interleave(3, dim=0), torch.eye(3).repeat(2, 1)], 1)[:, None]
    assert m.log_prob(x, c).exp().sum().item() == pytest.approx(1, abs=1e-6)
    old = m.interaction.detach().clone()
    m.fit(x.repeat(1, 3, 1), covariates=c, method="pcd", epochs=2, batch_size=4)
    assert not torch.equal(old, m.interaction)
    v = m.sample(6, 4, covariates=c, k=2)
    assert (v[..., :2].sum(-1) == 1).all() and (v[..., 2:].sum(-1) == 1).all()
    assert m.forecast(x, 3, covariates=c).shape == (6, 3, 5)
    with pytest.raises(ValueError):
        m(x * 0, c)
