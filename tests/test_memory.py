import pytest
import torch

from temporal_boltzmann.core import RTRBM


@pytest.mark.parametrize(
    "kind", ["none", "diagonal", "structured", "lstm", "attention", "rnn", "multilag"]
)
def test_temporal_mechanism(kind):
    torch.manual_seed(5)
    opts = {"temporal_lags": (1, 3)} if kind == "multilag" else {}
    m = RTRBM(3, 4, recurrence=kind, **opts).double()
    v = torch.randn(5, 5, 3, dtype=torch.double).sign().clamp_min(0)
    r = m(v)
    torch.testing.assert_close(r[:, :3], m(v[:, :3]))
    a = m._run(v)
    new = v.clone()
    new[:, 2:] = 1 - new[:, 2:]
    torch.testing.assert_close(a.hidden_bias[:, :3], m._run(new).hidden_bias[:, :3])
    if kind == "none":
        torch.testing.assert_close(m(v), m(v.flip(1)).flip(1))
    elif kind == "diagonal":
        torch.testing.assert_close(a.hidden_bias[:, 1], m.b + r[:, 0] * m.U.diag())
    elif kind == "multilag":
        torch.testing.assert_close(
            a.hidden_bias[:, 3], m.b + r[:, 2] @ m.U[0].T + r[:, 0] @ m.U[1].T
        )
    elif kind == "rnn":
        assert not torch.equal(a.visible_bias[:, 0], a.visible_bias[:, 1])
    elif kind == "lstm":
        assert not torch.allclose(a.hidden_bias[:, 2], m.b + r[:, 1] @ m.U.T)
    m.loss(v, method="exact").backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, (
                name
            )
    m.fit(v, batch_size=2)
    assert m.sample(2, 4).shape == (2, 4, 3)


def test_shared_block_graph_and_masked_gradients():
    A = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    m = RTRBM(
        3,
        2,
        recurrence="structured",
        visible_groups=[0, 0, 1],
        hidden_groups=[0, 1],
        graph=A,
        temporal_lags=[1, 2],
    )
    w, u = m._weights()
    assert w[0, 2] == 0 and (u[:, 0, 1] == 0).all()
    v = torch.rand(4, 4, 3).round()
    m.loss(v, method="exact").backward()
    assert m.W.grad[0, 2] == 0 and (m.U.grad[:, 0, 1] == 0).all()
    assert m.W.grad[1, 2] != 0
    for opts in [
        {"recurrence": "bad"},
        {"temporal_lags": [0]},
        {"temporal_lags": [1, 1]},
        {"recurrence": "rnn", "temporal_lags": [1, 3]},
        {
            "recurrence": "structured",
            "graph": torch.ones(3, 3),
            "hidden_groups": [0, 1],
            "visible_groups": [0, 0, 1],
        },
    ]:
        with pytest.raises(ValueError):
            RTRBM(3, 2, **opts)


def test_sparse_penalty_and_frozen_spatial_weights():
    m = RTRBM(3, 2, sparsity="group_lasso")
    w = m.W.detach().clone()
    torch.testing.assert_close(m.penalty(), w.norm(dim=1).sum())
    m.fit(torch.rand(5, 3, 3).round(), w_lr_scale=0, penalty_weight=0.1)
    assert torch.equal(m.W, w)


def test_structured_slab_has_no_cross_block_leakage():
    m = RTRBM(
        2, 2, visible="gaussian", hidden="spike_slab", recurrence="structured", graph=torch.eye(2)
    )
    v = torch.zeros(1, 3, 2)
    delta = v.clone()
    delta[..., 1] = 3
    torch.testing.assert_close(m(v)[..., 0], m(delta)[..., 0])


def test_data_driven_graph_and_regularizers():
    m = RTRBM(3, 3, recurrence="structured", sparsity="squared_l1")
    assert torch.allclose(m.penalty(), m._weights()[0].abs().sum(1).square().sum())
    m.fit(torch.rand(5, 4, 3).round(), graph_penalty=0.1, penalty_weight=0.1)
    assert (m.memory.graph().diag() == 1).all()
    m = RTRBM(3, 3, sparsity="l1")
    torch.testing.assert_close(m.penalty(), m.W.abs().sum())


def test_no_leakage_into_future_log_probability():
    m = RTRBM(3, 2, recurrence="structured").double()
    x = torch.rand(2, 5, 3, dtype=torch.double).round()
    g = torch.autograd.grad(m.log_prob(x).sum(), m.memory.graph.logits)[0][0, 1]
    with torch.no_grad():

        def change(d):
            m.memory.graph.logits[0, 1] = d
            return m.log_prob(x).sum()

        d = 1e-5
        numeric = (change(d) - change(-d)) / (2 * d)
    torch.testing.assert_close(g, numeric, atol=1e-8, rtol=1e-4)
