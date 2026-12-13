import itertools

import pytest
import torch

from temporal_boltzmann.core import RTRBM


def test_binary_enumeration_and_recurrence():
    m = RTRBM(2, 2).double()
    v = torch.tensor(list(itertools.product([0.0, 1.0], repeat=2)), dtype=torch.double)
    x = v[[1, 2, 3]].unsqueeze(0)
    with torch.no_grad():
        m.a.copy_(torch.tensor([0.1, -0.2]))
        m.b.fill_(0.2)
        m.b_init.fill_(-0.3)
    r = []
    logp = x.new_zeros(())
    for frame in x[0]:
        bias = m.b_init if not r else m.b + m.U @ r[-1]
        scores = torch.stack([torch.stack([w @ m.a + h @ (m.W @ w + bias) for h in v]) for w in v])
        i = (v == frame).all(1).nonzero().item()
        r.append(scores[i].softmax(0) @ v)
        logp = logp + scores[i].logsumexp(0) - scores.flatten().logsumexp(0)
    torch.testing.assert_close(m(x)[0], torch.stack(r))
    torch.testing.assert_close(m.log_prob(x)[0], logp)
    for p in (m.W, m.U, m.b_init):
        torch.testing.assert_close(
            torch.autograd.grad(m.log_prob(x).sum(), p)[0],
            torch.autograd.grad(logp, p, retain_graph=True)[0],
        )


def test_causality_and_state_reset():
    m = RTRBM(3, 4)
    x = torch.rand(3, 5, 3).round()
    torch.testing.assert_close(m(x[:1, :3]), m(x)[:1, :3])
    for bad in (torch.zeros(2, 3), torch.zeros(0, 2, 3), torch.full_like(x, float("nan")), x + 2):
        with pytest.raises(ValueError):
            m(bad)
    with pytest.raises(ValueError):
        RTRBM(30, 40).log_prob(torch.zeros(1, 2, 30))


@pytest.mark.parametrize("method", ["cd", "pcd", "exact"])
def test_learning_and_checkpoint(method):
    torch.manual_seed(23)
    x = torch.randint(2, (7, 4, 3)).float()
    m = RTRBM(3, 5)
    w = m.W.detach().clone()
    u = m.U.detach().clone()
    trace = m.fit(x, epochs=2, method=method, k=2, batch_size=3)
    assert len(trace) == 2 and torch.isfinite(torch.tensor(trace)).all()
    assert not torch.equal(w, m.W) and not torch.equal(u, m.U)
    n = RTRBM(3, 5)
    n.load_state_dict(m.state_dict())
    torch.testing.assert_close(n(x), m(x))
    assert n.reconstruct(x).shape == x.shape
    sample = n.sample(2, 7, k=3)
    assert sample.shape == (2, 7, 3) and (sample == sample.round()).all()
    torch.manual_seed(3)
    expected = n.forecast(x[:2], 3)
    torch.manual_seed(3)
    assert torch.equal(expected, n.forecast(x[:2], 3))
    assert expected.shape == (2, 3, 3) and not expected.requires_grad


def test_exact_fit_checks_all_batches_before_updating():
    m = RTRBM(1, 1)
    x = torch.tensor([[[1.0]], [[0.5]]])
    before = {name: tensor.clone() for name, tensor in m.state_dict().items()}
    with pytest.raises(ValueError):
        m.fit(x, method="exact", batch_size=1, shuffle=False)
    torch.testing.assert_close(m.state_dict(), before, rtol=0, atol=0)
    assert len(m.fit(x, method="cd")) == 1


def test_loss_reduces_on_persistent_bits():
    x = torch.tensor([[[0.0], [0.0], [0.0]], [[1.0], [1.0], [1.0]]])
    torch.manual_seed(15)
    m = RTRBM(1, 3)
    before = m.log_prob(x).mean().item()
    m.fit(x, method="exact", lr=0.12, epochs=100)
    assert m.log_prob(x).mean().item() > before + 0.8
    for kw in [{"k": 0}, {"batch_size": 0}, {"method": "oops"}]:
        with pytest.raises(ValueError):
            m.fit(x, **kw)


@pytest.mark.parametrize(
    "bad", [{"lr": float("inf")}, {"penalty_weight": float("nan")}, {"w_lr_scale": float("inf")}]
)
def test_invalid_rates_cannot_corrupt_weights(bad):
    m = RTRBM(3, 2)
    original = m.W.detach().clone()
    with pytest.raises(ValueError):
        m.fit(torch.ones(3, 3, 3), **bad)
    assert torch.equal(original, m.W)


def test_guard_counts_broadcast_visible_workspace():
    m = RTRBM(13, 1)
    with pytest.raises(ValueError, match="too large"):
        m.log_prob(torch.ones(220, 1, 13))
