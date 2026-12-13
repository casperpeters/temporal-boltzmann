import torch

from .panel import MODELS, SUBJECTS, complete, fit
from .predict import evaluate, predict


def test_fixed_seed_pairing_and_transfer():
    x = torch.randint(2, (12, 10, 6)).float()
    a = fit("binary", x, 42, epochs=2)
    b = fit("binary", x, 42, epochs=2)
    torch.testing.assert_close(a.W, b.W, atol=0, rtol=0)
    frozen = fit("transfer_frozen", x, 42, epochs=2)
    source = fit("static_drelu", x, 42, epochs=2)
    torch.testing.assert_close(frozen.W, source.W, atol=0, rtol=0)
    assert (a.W != frozen.W).any()


def test_all_configs_and_clamping():
    x = torch.randint(2, (12, 10, 6)).float()
    for key in MODELS + SUBJECTS:
        c = {"covariates": torch.randn(12, 1)} if key in SUBJECTS else {}
        m = fit(key, x, 23, epochs=1, cond=c)
        s, l = predict(m, x, c)
        assert 0 < evaluate(s, l, x)["nll"] < 10
        if key == "multimodal":
            hat = complete(m, x[:, :, :3], 23)
            assert hat.shape == x[:, :, :3].shape and ((hat >= 0) & (hat <= 1)).all()
