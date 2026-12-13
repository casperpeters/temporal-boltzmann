"""Transfer execution policy, independent of the historical paper estimator."""

import pytest
import torch

from temporal_boltzmann import TransferRTRBM


def test_transfer_defaults_and_sparsity():
    w = torch.tensor([[1.0, -2.0, 0.0], [-5.0, 0.0, 4.0]])
    m = TransferRTRBM(w)
    assert (m.precision, m.backend, m.cd_backend) == ("strict", "auto", "torch")
    before = {name: p.clone() for name, p in m.state_dict().items()}
    with pytest.raises(ValueError, match="sparsity"):
        m.fit(torch.ones(3, 2, 3), penalty_weight=1e-4)
    for key, p in m.state_dict().items():
        assert torch.equal(p, before[key])
    model = TransferRTRBM(w, sparsity="squared_l1")
    expected = 2 * w.abs().sum(1, keepdim=True) * w.sign()
    torch.testing.assert_close(torch.autograd.grad(model.penalty(), model.W)[0], expected)
    model.fit(torch.ones(3, 2, 3), penalty_weight=1e-4)


@pytest.mark.parametrize(
    "bad", [{"precision": "turbo"}, {"backend": "magic"}, {"sparsity": "oops"}]
)
def test_invalid_policy(bad):
    with pytest.raises(ValueError):
        TransferRTRBM(torch.zeros(2, 3), **bad)


@pytest.mark.parametrize("steps", [1, 8])
def test_balanced_preserves_gradients_and_causality(steps):
    torch.manual_seed(55)
    x = torch.rand(4, steps, 10, dtype=torch.double)[:, :, ::2]
    ref = TransferRTRBM(torch.randn(8, 5, dtype=x.dtype))
    m = TransferRTRBM(ref.W, precision="balanced")
    m.load_state_dict(ref.state_dict())
    # Singleton dimensions can retain an arbitrary stride. Check actual storage sharing.
    assert m._run(x).visible_bias.data_ptr() == m.a.data_ptr()
    torch.testing.assert_close(m(x), ref(x), atol=1e-12, rtol=1e-12)
    for model in (m, ref):
        torch.manual_seed(67)
        model.loss(x, k=3).backward()
    for p, q in zip(ref.parameters(), m.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-12, rtol=1e-12)
    y = x.clone()
    y[:, 1:] = 0
    torch.testing.assert_close(m(x)[:, :1], m(y)[:, :1], atol=0, rtol=0)
    with pytest.raises(ValueError):
        m(x, covariates=torch.ones(4, 1))


def test_do_not_silently_change_requested_backend():
    w = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="fast"):
        TransferRTRBM(w, precision="fast", backend="torch")
    for options in ({"backend": "triton"}, {"precision": "fast"}):
        m = TransferRTRBM(w, **options)
        with pytest.raises(RuntimeError, match="CUDA"):
            m.fit(torch.ones(2, 4, 3))
        assert torch.equal(w, m.W)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("method", ["cd", "pcd"])
def test_cuda_strict_and_fast(method):
    pytest.importorskip("triton")
    if not torch.version.cuda or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA SM80+")
    torch.manual_seed(51)
    x = torch.rand(11, 7, 213, device="cuda")
    ref = TransferRTRBM(torch.randn(19, 213, device="cuda") * 0.01, backend="torch")
    state = {key: value.clone() for key, value in ref.state_dict().items()}
    for precision in ["strict", "balanced", "fast"]:
        model = TransferRTRBM(ref.W, precision=precision)
        model.load_state_dict(state)
        if precision == "fast" and tuple(map(int, torch.__version__.split(".")[:2])) < (2, 11):
            with pytest.raises(RuntimeError, match="PyTorch"):
                model.loss(x)
            continue
        assert model.cd_backend == "triton"
        torch.manual_seed(17)
        hist = model.fit(x, batch_size=4, method=method, epochs=2, k=4)
        assert torch.isfinite(torch.tensor(hist)).all()
        assert not torch.equal(model.W, state["W"])
        if precision == "strict":
            rng = torch.cuda.get_rng_state()
            torch.manual_seed(17)
            assert hist == ref.fit(x, batch_size=4, method=method, epochs=2, k=4)
            assert torch.equal(rng, torch.cuda.get_rng_state())
            for p, q in zip(ref.parameters(), model.parameters(), strict=True):
                assert p.grad is not None and q.grad is not None
                assert torch.equal(p, q) and torch.equal(p.grad, q.grad)
        if precision == "fast":
            assert not torch.equal(rng, torch.cuda.get_rng_state())
        else:
            assert model.double().cd_backend == "torch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_memory_and_late_invalid_inputs():
    m = TransferRTRBM(torch.zeros(12, 512, device="cuda"))
    x = torch.rand(64, 128, 512, device="cuda")
    for bad in [float("nan"), float("inf"), -0.1, 1.1]:
        x[-1, -1, -1] = bad
        with pytest.raises(ValueError):
            m.fit(x, batch_size=1, shuffle=False)
    assert not m.W.any()
    x[-1, -1, -1] = 0.5
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m._check(x)
    assert torch.cuda.max_memory_allocated() - base < x.numel()
