"""Independent checks of the dReLU density and its conditional moments."""

import math

import pytest
import torch
from scipy.integrate import quad

from temporal_boltzmann.drelu import DReLU


def _asymmetric_units():
    units = DReLU(2, device="cpu").double()
    with torch.no_grad():
        units.theta_plus.copy_(torch.tensor([0.6, -0.75]))
        units.theta_minus.copy_(torch.tensor([-0.8, 0.35]))
        units.raw_gamma_plus.copy_(torch.tensor([-0.3, 0.9]))
        units.raw_gamma_minus.copy_(torch.tensor([0.7, -0.6]))
    return units


@torch.no_grad()
def _integral(units, field, power, scale=1):
    """Integrate y**power against the unnormalized density at h = y / scale, in dy."""

    def moment(j, x):
        def side(lo, hi, gamma, theta):
            def integrand(y):
                # Substitute y = scale * h to resolve narrow tails at the origin.
                h = y / scale
                return y**power * math.exp((x - theta) * h - gamma * h**2 / 2)

            return quad(integrand, lo, hi, epsabs=1e-13, epsrel=1e-13)[0]

        return side(0, math.inf, units.gamma_plus[j].item(), units.theta_plus[j].item()) + side(
            -math.inf, 0, units.gamma_minus[j].item(), units.theta_minus[j].item()
        )

    return torch.tensor(
        [
            [moment(j, x) for j, x in enumerate(row)]
            for row in field.reshape(-1, units.n_hidden).tolist()
        ],
        dtype=field.dtype,
    ).reshape_as(field)


def test_log_partition_matches_quadrature():
    units = _asymmetric_units()
    field = torch.tensor([[[-1.2, 0.4], [0.0, 0.0], [1.1, -1.5]]], dtype=torch.double)
    expected = _integral(units, field, 0).log()
    torch.testing.assert_close(units.log_partition(field), expected, atol=1e-12, rtol=1e-12)


def test_mean_and_field_derivatives_match_quadrature():
    units = _asymmetric_units()
    field = torch.tensor([[-2.2, 1.7], [0.0, -0.5]], dtype=torch.double, requires_grad=True)
    norm = _integral(units, field, 0)
    expected = _integral(units, field, 1) / norm
    variance = _integral(units, field, 2) / norm - expected.square()
    mean = units.mean(field)
    log_z_grad = torch.autograd.grad(units.log_partition(field).sum(), field)[0]
    mean_grad = torch.autograd.grad(mean.sum(), field)[0]
    torch.testing.assert_close(mean, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(log_z_grad, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(mean_grad, variance, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype, tol", [(torch.float, 2e-5), (torch.double, 2e-11)])
@pytest.mark.parametrize("scale", [3.5, 6, 50, 1_000_000])
def test_concentrated_tails_preserve_moments_and_gradients(scale, dtype, tol):
    units = DReLU(1).to(dtype)
    with torch.no_grad():
        units.theta_plus.fill_(scale)
        units.theta_minus.fill_(-2 * scale)
    field = torch.zeros(1, dtype=dtype, requires_grad=True)
    norm = _integral(units, field, 0, scale)
    expected = _integral(units, field, 1, scale) / norm
    variance = _integral(units, field, 2, scale) / norm - expected.square()
    log_z = units.log_partition(field)
    mean = units.mean(field)
    grad_log_z = torch.autograd.grad(log_z.sum(), field)[0]
    grad_mean = torch.autograd.grad(mean.sum(), field)[0]
    torch.testing.assert_close(log_z, (norm / scale).log(), atol=tol, rtol=0)
    torch.testing.assert_close(mean * scale, expected, atol=tol, rtol=0)
    torch.testing.assert_close(grad_log_z * scale, expected, atol=tol, rtol=0)
    torch.testing.assert_close(grad_mean * scale**2, variance, atol=tol, rtol=0)


def test_two_well_parameter_gradients_keep_both_halves():
    # The log(2) correction to the total log mass rounds away in float32.
    units = DReLU(1).float()
    offset = 10_000.0
    with torch.no_grad():
        units.theta_plus.fill_(-offset)
        units.theta_minus.fill_(offset)
    field = torch.zeros(1, dtype=torch.float)
    units.log_partition(field).sum().backward()
    assert units.theta_plus.grad.item() == pytest.approx(-offset / 2)
    assert units.theta_minus.grad.item() == pytest.approx(offset / 2)
    # Each half has probability 1/2 and E[h² | side] = offset² + 1 to float precision.
    dg_draw = 0.5 / (math.log(2) + 1e-6)
    for raw in (units.raw_gamma_plus, units.raw_gamma_minus):
        assert raw.grad.item() == pytest.approx(-0.25 * (offset**2 + 1) * dg_draw)


def test_seeded_conditional_samples_match_quadrature():
    units = _asymmetric_units()
    field = torch.tensor([[0.15, -0.5], [1.1, 0.6]], dtype=torch.double, requires_grad=True)
    norm = _integral(units, field, 0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5517)
        draws = units.sample(field.expand(60_000, -1, -1))
    assert draws.shape == (60_000, *field.shape)
    assert not draws.requires_grad
    for power in (1, 2):
        expected = _integral(units, field, power) / norm
        variance = _integral(units, field, 2 * power) / norm - expected.square()
        error = draws.pow(power).mean(dim=0) - expected
        assert (error.abs() < 6 * (variance / draws.shape[0]).sqrt()).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_seeded_far_tail_samples_are_non_degenerate(dtype):
    units = DReLU(1).to(dtype)
    scale = 128
    with torch.no_grad():
        units.theta_plus.fill_(scale)
        units.theta_minus.fill_(-2 * scale)
    field = torch.zeros(1, dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(746)
        samples = units.sample(field.expand(50_000, -1))
    assert samples.dtype == field.dtype
    assert torch.isfinite(samples).all()
    assert (samples != 0).float().mean() > 0.999
    # Both Gaussian CDFs underflow; the narrow sides have ~2:1 probability.
    assert (samples > 0).float().mean().item() == pytest.approx(2 / 3, abs=0.015)
    scaled = samples.double() * scale
    ref = field.double()
    norm = _integral(units, ref, 0, scale)
    for power in (1, 2):
        expected = _integral(units, ref, power, scale) / norm
        assert scaled.pow(power).mean().item() == pytest.approx(expected.item(), abs=0.08)


@pytest.mark.parametrize("method", ["log_partition", "mean", "sample"])
def test_rejects_nonfloating_or_broadcastable_wrong_shape(method):
    conditional = getattr(DReLU(2), method)
    with pytest.raises(ValueError, match="n_hidden"):
        conditional(torch.zeros(5, 1))
    with pytest.raises(ValueError, match="n_hidden"):
        conditional(torch.tensor(1.0))
    with pytest.raises(TypeError, match="floating"):
        conditional(torch.tensor([0, 1]))


@pytest.mark.parametrize("count", [0, -1])
def test_hidden_size_must_be_positive(count):
    with pytest.raises(ValueError, match="n_hidden"):
        DReLU(count)


def test_large_equal_height_wells_keep_their_relative_widths():
    units = DReLU(1).float()
    with torch.no_grad():
        units.raw_gamma_minus.fill_(2.0)
        sigma = units.gamma_minus.rsqrt()
        units.theta_minus.fill_(8192)
        peak = units.theta_minus * sigma
        units.theta_plus.copy_(-peak)
    field = torch.zeros(1, requires_grad=True)
    # Both standardized centers are peak. Half masses are proportional to
    # 1 and sigma, with locations peak and -sigma*peak to machine precision.
    expected = peak * (1 - sigma)
    derivative = torch.autograd.grad(units.log_partition(field).sum(), field)[0]
    torch.testing.assert_close(units.mean(field), expected)
    torch.testing.assert_close(derivative, expected)
