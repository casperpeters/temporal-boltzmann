import itertools

import pytest
import torch

from temporal_boltzmann.classifiers import ARTRBM
from temporal_boltzmann.core import RTRBM
from temporal_boltzmann.models import RBM, TransferRTRBM


def test_intrinsic_drelu_normalization_and_gradient():
    m = RTRBM(2, 2, hidden="drelu").double()
    v = torch.tensor(list(itertools.product([0.0, 1.0], repeat=4)), dtype=torch.double).reshape(
        -1, 2, 2
    )
    with torch.no_grad():
        m.units.law.theta_plus.fill_(0.25)
    torch.testing.assert_close(m.log_prob(v).logsumexp(0), v.new_zeros(()))
    m.loss(v[:5], method="exact").backward()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    analytic = m.U.grad[0, 1].item()
    with torch.no_grad():

        def move(d):
            m.U[0, 1] += d
            return m.loss(v[:5], method="exact").item()

        numeric = (move(1e-5) - move(-2e-5)) / (2e-5)
    assert analytic == pytest.approx(numeric, abs=1e-8)


def test_structured_multilag_continuous_state_and_transfer():
    torch.manual_seed(9)
    x = torch.rand(6, 6, 5).round()
    m = RTRBM(
        5,
        3,
        hidden="drelu",
        recurrence="structured",
        temporal_lags=[1, 2, 4],
        sparsity="group_lasso",
    )
    m.fit(x, epochs=2, penalty_weight=0.01, graph_penalty=0.01)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.sample(2, 3, k=2).shape == (2, 3, 5)
    source = RBM(5, 3, hidden="drelu", sparsity="squared_l1")
    source.fit(x, epochs=2, penalty_weight=0.001)
    target = TransferRTRBM(source.W)
    target.fit(x, epochs=2)
    assert not torch.equal(source.W, target.W)
    assert target.hidden == "bernoulli"


def test_attention_joint_training():
    torch.manual_seed(71)
    x = torch.rand(7, 5, 4).round()
    m = ARTRBM(RTRBM(4, 3), 3, 2)
    w = m.encoder.W.detach().clone()
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    target = x[:, 0, 0].long()
    for _ in range(5):
        opt.zero_grad()
        m.loss(x, target).backward()
        opt.step()
    assert not torch.equal(w, m.encoder.W) and m.encoder.U.grad.abs().max() > 0
    torch.testing.assert_close(m.attention_weights(x).sum(1), torch.ones(len(x)))


def test_input_gate_is_label_conditioned_before_cell_update():
    from temporal_boltzmann.classifiers import GatedSCRBM

    torch.manual_seed(65)
    x = torch.rand(3, 2, 4)
    m = GatedSCRBM(4, 3, 2, gate="input")
    y = torch.randint(2, (3, 2))
    field = m.input(x[:, 0])
    i = (field + m.class_weight[y[:, 0]]).sigmoid()
    o, _, d = m.cell_gates(torch.cat([x[:, 0], torch.zeros_like(i)], -1)).chunk(3, -1)
    h = o.sigmoid() * (i * d).tanh()
    second = m.input(x[:, 1]) + m.recurrent(h)
    expected = m.class_bias + torch.nn.functional.softplus(second[:, None] + m.class_weight).sum(-1)
    torch.testing.assert_close(m(x, y)[:, 1], expected)
    m.loss(x, y).backward()
    assert m.cell_gates.weight.grad.abs().max() > 0
    with pytest.raises(ValueError):
        GatedSCRBM(4, 3, 2, gate="other")


def test_zhang_attention_equations_8_and_9_with_pretrained_rtrbm():
    x = torch.rand(6, 5, 4).round()
    m = ARTRBM(RTRBM(4, 3), 3, 2, projection_bias=False)
    m.encoder.fit(x, epochs=1)
    m.encoder.requires_grad_(False)
    h = m.encoder(x)
    e = (h @ m.attention_projection.weight.T).tanh() @ m.attention_score.weight.T
    torch.testing.assert_close(m(x), m.classifier((e.softmax(1) * h).sum(1)))
