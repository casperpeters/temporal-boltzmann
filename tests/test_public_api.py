"""One executable training and restoration contract for all public models."""

import pytest
import torch
from torch import nn

import temporal_boltzmann as tb

# name, constructor arguments, nondefault options. These are configurations,
# not a count of distinct papers or independent model families.
GENERATORS = {
    "binary": ("RTRBM", {}),
    "two_bias": ("RTRBM", {"visible_feedback": True}),
    "static": ("RBM", {}),
    "static_drelu": ("RBM", {"hidden": "drelu"}),
    "recurrent_drelu": ("RTRBM", {"hidden": "drelu"}),
    "diagonal": ("RTRBM", {"recurrence": "diagonal"}),
    "multilag": ("RTRBM", {"recurrence": "multilag", "temporal_lags": (1, 2)}),
    "causal_attention": ("RTRBM", {"recurrence": "attention"}),
    "learned_graph": ("SRTRBM", {}),
    "fixed_graph": ("SRTRBM", {"graph": [[1, 0], [1, 1]]}),
    "structured_gaussian": ("SRTRBM", {"visible": "gaussian"}),
    "fixed_gaussian": ("GaussianRTRBM", {}),
    "learned_log_scale": ("VarianceGaussianRTRBM", {}),
    "direct_scale": ("RTVarianceGaussianRBM", {}),
    "rules": ("RTGBRBM", {}),
    "spike_slab": ("SSRTRBM", {}),
    "structured_spike_slab": ("SSSRTRBM", {}),
    "lstm": ("LSTMRTRBM", {}),
    "rnn": ("RNNRBM", {}),
    "observed": ("CRBM", {}),
    "reservoir": ("EchoStateCRBM", {}),
    "multimodal": ("RTMRBM", {}),
    "transfer": ("TransferRTRBM", {}),
    "subject_binary": ("HDRBM", {}),
    "subject_categorical": ("HDRBM", {"categories": [2, 2]}),
}
OTHERS = [
    "TRBM",
    "RTDBN",
    "AdaptiveRTDBN",
    "DenoisingRTDBN",
    "SCRBM",
    "RTDRBM",
    "GatedSCRBM",
    "ARTRBM",
]


def test_catalogue_covers_public_model_classes():
    public = {
        n
        for n in tb.__all__
        if isinstance(getattr(tb, n), type) and issubclass(getattr(tb, n), nn.Module)
    }
    assert public == {cls for cls, _ in GENERATORS.values()} | set(OTHERS) | {"DReLU", "RTDFHead"}


@pytest.mark.parametrize("name", GENERATORS)
def test_generators(name):
    torch.manual_seed(501)
    cls, kwargs = GENERATORS[name]
    args = {
        "RTMRBM": ((2, 2), 2),
        "TransferRTRBM": (torch.randn(2, 4) * 0.2,),
        "HDRBM": (4, 2, 1),
    }.get(cls, (4, 2))

    def make():
        return getattr(tb, cls)(*args, **kwargs).double()

    model = make()
    x = torch.randn(5, 4, 4, dtype=torch.double)
    if model.visible == "bernoulli":
        x = (x > 0).double()
    if model.visible == "categorical":
        x = torch.nn.functional.one_hot(torch.randint(2, (5, 4, 2)), 2).flatten(-2).double()
    cond = {"covariates": torch.randn(5, 1, dtype=x.dtype)} if cls == "HDRBM" else {}
    original = model.W.detach().clone()
    model.fit(x, epochs=2, method="exact", batch_size=3, **cond)
    assert not torch.equal(model.W, original)
    assert model(x, **cond).shape == (5, 4, 2)
    torch.testing.assert_close(model(x, **cond)[:, :2], model(x[:, :2], **cond))
    assert torch.isfinite(model.log_prob(x, **cond)).all()
    assert torch.isfinite(model.forecast(x, 2, k=2, **cond)).all()
    assert torch.isfinite(model.reconstruct(x, **cond)).all()
    restored = make()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.log_prob(x, **cond), model.log_prob(x, **cond))


@pytest.mark.parametrize("name", OTHERS + ["GatedSCRBM.input"])
def test_other_models(name):
    torch.manual_seed(220)
    x = torch.rand(6, 5, 4, dtype=torch.double).round()

    def make():
        if name == "ARTRBM":
            return tb.ARTRBM(tb.RTRBM(4, 3), 3, 2).double()
        if name == "GatedSCRBM.input":
            return tb.GatedSCRBM(4, 3, 2, gate="input").double()
        args = (4, 3) if name == "TRBM" else (4, [3, 2]) if name.endswith("DBN") else (4, 3, 2)
        return getattr(tb, name)(*args).double()

    model = make()
    previous = model(x).detach()
    if name.endswith("DBN"):
        model.fit(x, epochs=2)
        if name == "DenoisingRTDBN":
            model.denoise_fit(x)
        if name == "AdaptiveRTDBN":
            model.adapt(x)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(2):
            opt.zero_grad()
            y = x[..., 0].long()
            loss = (
                model.loss(x)
                if name == "TRBM"
                else model.loss(x, y[:, 0] if name == "ARTRBM" else y)
            )
            loss.backward()
            opt.step()
    assert not torch.equal(model(x), previous) and torch.isfinite(model(x)).all()
    restored = make()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(x), model(x))
