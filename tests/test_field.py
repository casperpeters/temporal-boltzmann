"""Check the mean-field updates independently of any image feature extractor."""

import pytest
import torch

from temporal_boltzmann import RTDFHead


def test_two_frame_one_iteration_reference():
    torch.manual_seed(7)
    m = RTDFHead([0, 0, 1], 2, 3, iterations=1).double()
    v = torch.randn(2, 2, 3, 2, dtype=torch.double)
    aff = torch.rand(2, 2, 3, 3, dtype=torch.double)
    prior = m.temporal.b_init
    result = []
    with torch.no_grad():
        m.pairwise.normal_()

    def pool(x):
        return torch.cat([x[:, :2].mean(1), x[:, 2]], -1)

    for x, g in zip(v.unbind(1), aff.unbind(1)):
        q = x.softmax(-1)
        n = (prior + pool(q) @ m.temporal.W.T).sigmoid()
        g = g * (1 - torch.eye(3))
        high = (m.temporal.a + n @ m.temporal.W).reshape(2, 2, 2)[:, [0, 0, 1]]
        scores = x + high + (g @ q) @ m.pairwise.T
        result.append(scores)
        h = (pool(scores.softmax(-1)) @ m.temporal.W.T + prior).sigmoid()
        prior = m.temporal.b + h @ m.temporal.U.T
    torch.testing.assert_close(m(v, aff), torch.stack(result, 1))


def test_field_training_and_causality():
    torch.manual_seed(610)
    m = RTDFHead([0, 1, 1], 2, 4, iterations=2)
    x = torch.randn(5, 4, 3, 2)
    g = torch.rand(5, 4, 3, 3)
    y = torch.randint(2, (5, 4, 3))
    torch.testing.assert_close(m(x, g)[:, :2], m(x[:, :2], g[:, :2]))
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    initial = m.loss(x, y, g).item()
    for _ in range(12):
        opt.zero_grad()
        m.loss(x, y, g).backward()
        opt.step()
    assert m.loss(x, y, g).item() < initial
    assert m.temporal.U.grad.abs().max() > 0 and m.pairwise.grad.abs().max() > 0
    assert m(x).shape == x.shape
    with pytest.raises(ValueError):
        m(x, g[0])
    with pytest.raises(ValueError):
        RTDFHead([0, 2], 2, 4)
    with pytest.raises(ValueError):
        m(x[:, :, :1])
