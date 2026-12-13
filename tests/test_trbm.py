"""Independent checks of the stochastic, one-lag binary TRBM."""

from itertools import product

import pytest
import torch

from temporal_boltzmann.trbm import TRBM


def test_parameters_and_state_round_trip():
    model = TRBM(3, 2, device="cpu").double()
    assert {name: tuple(p.shape) for name, p in model.named_parameters()} == {
        "W": (2, 3),
        "U": (2, 2),
        "a": (3,),
        "b": (2,),
        "b_init": (2,),
    }
    restored = TRBM(3, 2).to(dtype=torch.float64, device="cpu")
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


def _model():
    model = TRBM(2, 2).double()
    with torch.no_grad():
        model.W.copy_(torch.tensor([[2.5, -0.5], [-0.75, 1.5]]))
        model.U.copy_(torch.tensor([[1.25, 2.75], [-2.0, 0.5]]))
        model.a.copy_(torch.tensor([-1.0, 0.25]))
        model.b.copy_(torch.tensor([-2.5, 0.75]))
        model.b_init.copy_(torch.tensor([0.75, -1.0]))
    return model


def _enumerate(model, steps):
    """Normalize the joint RBMs directly, then form *every* (visible, hidden) path."""

    def states(size):
        return torch.tensor(list(product((0, 1), repeat=size)), dtype=torch.double)

    def paths(size):
        return torch.tensor(list(product(range(size), repeat=steps)))

    v, h = states(model.n_visible), states(model.n_hidden)
    common = (v @ model.a)[:, None] + torch.einsum("vi,ji,sj->vs", v, model.W, h)
    first = (common + h @ model.b_init).exp()
    first = first / first.sum()
    coupling = torch.einsum("si,ij,rj->rs", h, model.U, h)
    conditional = (common + h @ model.b + coupling[:, None, :]).exp()
    conditional = conditional / conditional.sum(dim=(1, 2), keepdim=True)

    vi, hi = paths(len(v)), paths(len(h))
    weights = first[vi[:, :1], hi[:, 0]]
    for t in range(1, steps):
        weights = weights * conditional[hi[:, t - 1], vi[:, t, None], hi[:, t]]
    probability = weights.sum(dim=1)
    last_mean = (weights @ h[hi[:, -1]]) / probability[:, None]
    return v[vi], probability, last_mean


def _compare_gradients(model, actual, expected):
    grads = torch.autograd.grad(actual, model.parameters())
    references = torch.autograd.grad(expected, model.parameters())
    for value, reference in zip(grads, references, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-10, atol=1e-12)


def test_filter_matches_all_hidden_paths_for_every_visible_prefix():
    model = _model()
    tables = [_enumerate(model, t) for t in (1, 2, 3)]
    x = tables[-1][0]
    expected = torch.stack(
        [mean.repeat_interleave(len(x) // len(mean), dim=0) for _, _, mean in tables], dim=1
    )
    actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    _compare_gradients(model, actual.square().mean(), expected.square().mean())


def test_log_prob_and_gradients_match_full_enumeration():
    model = _model()
    for steps in (1, 3):
        x, probabilities, _ = _enumerate(model, steps)
        actual = model.log_prob(x)
        expected = probabilities.log()
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(actual.exp().sum(), actual.new_tensor(1.0))
        if steps > 1:
            _compare_gradients(model, actual.mean(), expected.mean())


def test_loss_trains_on_alternating_bits_better_than_any_independent_frames():
    model = TRBM(1, 1)
    with torch.no_grad():
        model.W.fill_(2.0)
        model.U.fill_(-1.0)
        model.a.fill_(-1.0)
        model.b.fill_(-0.5)
        model.b_init.fill_(-1.0)
    x = torch.tensor([[0.0, 1, 0, 1], [1.0, 0, 1, 0]]).unsqueeze(-1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.15)
    initial = model.loss(x).detach()
    torch.testing.assert_close(initial, -model.log_prob(x).mean())
    for _ in range(60):
        optimizer.zero_grad()
        model.loss(x).backward()
        optimizer.step()
    final = model.loss(x).detach()
    assert final < initial
    # Both bits occur equally often at every frame: p=1/2 is the best independent fit.
    assert final < 0.75 * x.size(1) * torch.log(x.new_tensor(2.0))


def test_sample_matches_joint_sequence_frequencies_including_history():
    model = _model()
    count, steps = 60000, 3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(174)
        samples = model.sample(batch_size=count, steps=steps)
    assert samples.shape == (count, steps, model.n_visible)
    assert samples.dtype == model.W.dtype and samples.device == model.W.device
    assert not samples.requires_grad
    assert ((samples == 0) | (samples == 1)).all()
    # Index entire sequences in the lexicographic order used by _enumerate.
    powers = 2 ** torch.arange(steps * model.n_visible - 1, -1, -1)
    codes = samples.flatten(1).long() @ powers
    _, expected, _ = _enumerate(model, steps)
    frequencies = torch.bincount(codes, minlength=len(expected)).double() / count
    stderr = (expected * (1 - expected) / count).sqrt()
    assert ((frequencies - expected).abs() < 6 * stderr + 1 / count).all()


@pytest.mark.parametrize("n_visible,n_hidden", [(0, 2), (2, 0), (-1, 2), (2, 1.5), (True, 1)])
def test_model_sizes_must_be_positive_integers(n_visible, n_hidden):
    with pytest.raises(ValueError, match="positive integer"):
        TRBM(n_visible, n_hidden)


@pytest.mark.parametrize("n_visible,n_hidden,why", [(1, 11, "n_hidden"), (16385, 10, "emission")])
def test_model_rejects_excessive_enumeration(n_visible, n_hidden, why):
    with pytest.raises(ValueError, match=why):
        TRBM(n_visible, n_hidden)


@pytest.mark.parametrize("method", ["log_prob", "sample"])
@torch.no_grad()
def test_batch_guard_caps_exponential_workspaces(method):
    model = TRBM(1, 10)
    with pytest.raises(ValueError, match="batch"):
        if method == "sample":
            model.sample(16385, 2)
        else:
            model.log_prob(torch.zeros(17, 2, 1))


@pytest.mark.parametrize("batch,steps", [(0, 3), (2, 0), (1, 0.5), (-1, 1)])
def test_sampling_requires_positive_integer_sizes(batch, steps):
    with pytest.raises(ValueError, match="positive integer"):
        TRBM(1, 1).sample(batch, steps)


@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 3), (0, 3, 2), (2, 0, 2)])
def test_filter_requires_nonempty_batch_time_visible(shape):
    with pytest.raises(ValueError, match="batch, time, 2"):
        TRBM(2, 1)(torch.zeros(shape))


@pytest.mark.parametrize("value", [0.1, -1.0, float("nan"), float("inf")])
def test_log_prob_rejects_nonbinary_observations(value):
    with pytest.raises(ValueError, match="binary"):
        TRBM(1, 1).log_prob(torch.tensor([[[value]]]))


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_expected_model_dtype_is_explicit(dtype):
    with pytest.raises(TypeError, match="torch.float64"):
        TRBM(2, 1).double().loss(torch.zeros(1, 1, 2, dtype=dtype))


def test_rare_independent_visible_does_not_destroy_filter_or_gradients():
    # A common offset can dwarf the state-dependent logits in float32.
    model = TRBM(2, 1)
    with torch.no_grad():
        model.W.copy_(torch.tensor([[0.0, 2.0]]))
        model.U.zero_()
        model.a.copy_(torch.tensor([1e8, -1.0]))
        model.b_init.fill_(0.5)
        model.b.fill_(-0.75)
    x = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    expected = torch.sigmoid(torch.tensor([[[2.5], [-0.75]]]))
    actual = model(x)
    torch.testing.assert_close(actual, expected)
    model.loss(x).backward()
    torch.testing.assert_close(model.a.grad[0], torch.tensor(1.0))
    torch.testing.assert_close(
        model.b_init.grad, torch.sigmoid(torch.tensor([1.5])) - expected[0, 0]
    )
