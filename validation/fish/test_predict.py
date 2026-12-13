import pytest
import torch

from temporal_boltzmann import HDRBM, RBM, RTRBM, TRBM

from .predict import bases, evaluate, predict


@pytest.mark.parametrize("kind", ["binary", "drelu", "trbm", "subject", "categories"])
def test_exact_joint_forecast_uses_only_prefix(kind):
    torch.manual_seed(4)
    x = torch.randint(2, (4, 6, 3)).double()
    cond = {}
    if kind == "trbm":
        model = TRBM(3, 3)
    elif kind in ("subject", "categories"):
        model = HDRBM(
            6 if kind == "categories" else 3,
            3,
            1,
            categories=[2] * 3 if kind == "categories" else None,
        )
        cond = {"covariates": torch.randn(4, 1, dtype=x.dtype)}
    else:
        model = RTRBM(3, 3, hidden="drelu" if kind == "drelu" else "bernoulli")
    model.double()

    def encode(v):
        return (
            torch.nn.functional.one_hot(v.long(), 2).flatten(-2).double()
            if kind == "categories"
            else v
        )

    states, logp = predict(model, x, cond)
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones_like(x[..., 0]))
    assert logp.shape == (4, 6, 8)
    pos = (x.unsqueeze(-2) == states).all(-1)
    torch.testing.assert_close((logp * pos).sum((1, 2)), model.log_prob(encode(x), **cond))
    altered = x.clone()
    altered[:, 2:] = 1 - x[:, 2:]
    torch.testing.assert_close(logp[:, :3], predict(model, altered, cond)[1][:, :3])
    assert evaluate(states, logp, x)["brier"] > 0


def test_uniform_model_and_controls():
    m = RBM(2, 2).double()
    with torch.no_grad():
        m.W.zero_()
    x = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]], dtype=torch.double)
    s, l = predict(m, x, {})
    results = evaluate(s, l, x)
    assert results["brier"] == pytest.approx(0.25)
    assert results["nll"] == pytest.approx(2 * torch.log(torch.tensor(2.0)).item())
    for key, (s, l) in bases(x, x):
        assert torch.isfinite(l).all()
        torch.testing.assert_close(l.exp().sum(-1), torch.ones_like(x[..., 0]))
