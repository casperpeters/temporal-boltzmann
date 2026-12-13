"""Independent local energy, recurrence and learning checks for the classifiers."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from temporal_boltzmann.classifiers import ARTRBM, RTDRBM, SCRBM, GatedSCRBM

LABELERS = (RTDRBM, SCRBM, GatedSCRBM)


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(127)
        yield


def test_scrbm_logits_match_sum_over_binary_hidden_states():
    model = SCRBM(n_visible=3, n_hidden=2, n_classes=3, device="cpu").double()
    x = torch.tensor([[[1.0, -0.5, 0.1]], [[0.0, 0.4, -1.0]]], dtype=torch.double)
    hidden = x.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    with torch.no_grad():
        model.class_bias.copy_(x.new_tensor([-0.4, 0.3, 0.6]))
    field = model.input(x[:, 0])[:, None, :] + model.class_weight
    negative_energy = field @ hidden.T + model.class_bias[:, None]
    expected = negative_energy.logsumexp(-1)
    logits = model(x)
    assert logits.shape == (2, 1, 3)
    torch.testing.assert_close(logits[:, 0], expected)
    mass = negative_energy.exp().sum(-1)
    torch.testing.assert_close(logits[:, 0].softmax(-1), mass / mass.sum(-1, keepdim=True))


def test_scrbm_advances_with_soft_label_field():
    model = SCRBM(1, 1, 2).double()
    x = torch.tensor([[[1.0], [-1.0], [0.5]]], dtype=torch.double, requires_grad=True)
    u = x.new_tensor([-2.0, 0.9])
    with torch.no_grad():
        model.input.weight.fill_(0.7)
        model.input.bias.fill_(0.1)
        model.class_weight.copy_(u[:, None])
        model.recurrent.weight.fill_(1.5)
    expected = []
    h = x.new_zeros(())
    for value in x.flatten():
        a = 0.7 * value + 0.1 + 1.5 * h
        scores = (1 + (a + u).exp()).log()
        expected.append(scores)
        h = (a + scores.softmax(0) @ u).sigmoid()
    logits = model(x)
    torch.testing.assert_close(logits[0], torch.stack(expected))
    grad = torch.autograd.grad(logits[0, -1, 0], x)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected[-1][0], x)[0])
    assert grad[0, 0].abs() > 0


def test_teacher_forcing_uses_the_previous_class_vector_only():
    model = SCRBM(1, 1, 2).double()
    x = torch.zeros(2, 2, 1, dtype=torch.double)
    y = torch.tensor([[0, 1], [1, 0]])
    u = x.new_tensor([-1.0, 1.0])
    with torch.no_grad():
        model.input.bias.zero_()
        model.class_weight.copy_(u[:, None])
        model.recurrent.weight.fill_(2.0)
    scores = model(x, labels=y)
    torch.testing.assert_close(scores[:, 0], model(x)[:, 0])
    torch.testing.assert_close(scores[:, 1], F.softplus(2 * u.sigmoid()[:, None] + u))


def test_rtdrbm_has_a_direct_temporal_class_bias():
    model = RTDRBM(1, 1, 2).double()
    x = torch.zeros(1, 2, 1, dtype=torch.double)
    direction = x.new_tensor([-1.0, 2.0])
    with torch.no_grad():
        model.initial_hidden.fill_(0.25)
        model.input.bias.fill_(0.3)
        model.recurrent.weight.fill_(0.8)
        model.class_weight.zero_()  # No indirect class signal through hidden units.
        model.hidden_to_class.weight.copy_(direction[:, None])
    h = torch.stack([x.new_tensor(0.25), x.new_tensor(0.5).sigmoid()])
    expected = h[:, None] * direction + F.softplus(0.3 + 0.8 * h[:, None])
    torch.testing.assert_close(model(x)[0], expected)


def test_gated_scrbm_scores_the_output_gate_and_carries_cell_memory():
    model = GatedSCRBM(1, 1, 2).double()
    x = torch.tensor([[[1.0], [0.0], [-1.0]]], dtype=torch.double)
    u = x.new_tensor([-0.8, 1.0])
    with torch.no_grad():
        model.input.weight.fill_(0.4)
        model.input.bias.fill_(0.2)
        model.recurrent.weight.fill_(1.5)
        model.class_weight.copy_(u[:, None])
        model.cell_gates.weight.copy_(x.new_tensor([[0.7, 0.1], [0.5, -0.3], [1.2, 0.8]]))
        model.cell_gates.bias.copy_(x.new_tensor([0.1, 0.2, 0.5]))
    expected = []
    h = cell = x.new_zeros(())
    for value in x.flatten():
        i = (0.7 * value + 0.1 * h + 0.1).sigmoid()
        f = (0.5 * value - 0.3 * h + 0.2).sigmoid()
        o = 0.4 * value + 1.5 * h + 0.2
        candidate = 1.2 * value + 0.8 * h + 0.5
        scores = (1 + (o + u).exp()).log()
        expected.append(scores)
        cell = f * cell + i * candidate
        h = (o + scores.softmax(0) @ u).sigmoid() * cell.tanh()
    torch.testing.assert_close(model(x)[0], torch.stack(expected))


@pytest.mark.parametrize("cls", LABELERS)
def test_loss_is_teacher_forced_mean_ce_without_future_information(cls):
    model = cls(3, 5, 4, device="cpu").double()
    x = torch.randn(2, 5, 3, dtype=torch.double, requires_grad=True)
    y = torch.randint(4, (2, 5))
    loss = model.loss(x, y)
    logits = model(x, labels=y)
    assert logits.shape == (2, 5, 4)
    assert loss.ndim == 0
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), y))

    changed_y = y.clone()
    changed_y[:, 2:] = (changed_y[:, 2:] + 1) % 4
    other = model(x, labels=changed_y)
    torch.testing.assert_close(other[:, :3], logits[:, :3])
    assert not torch.allclose(other[:, 3], logits[:, 3])
    torch.testing.assert_close(model(x[:, :3], labels=y[:, :3]), logits[:, :3])
    torch.testing.assert_close(model(x[:, :3]), model(x)[:, :3])

    loss.backward()
    for p in (x, *model.parameters()):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", LABELERS)
def test_large_fields_give_finite_loss_and_gradients(cls):
    model = cls(1, 4, 2)
    x = torch.tensor([[[1000.0], [-1000.0]]], requires_grad=True)
    with torch.no_grad():
        model.input.weight.fill_(1.0)
        model.class_bias.copy_(torch.tensor([1000.0, -1000.0]))
    loss = model.loss(x, torch.tensor([[1, 0]]))
    assert loss.isfinite() and loss > 500
    loss.backward()
    for p in (x, *model.parameters()):
        assert p.grad is not None and p.grad.isfinite().all()
    probs = model(x).softmax(-1)
    torch.testing.assert_close(probs.sum(-1), torch.ones(1, 2))


def check_can_fit(model, x, y):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.08)
    initial = model.loss(x, y).item()
    for _ in range(60):
        optimizer.zero_grad()
        model.loss(x, y).backward()
        optimizer.step()
    assert model.loss(x, y).item() < 0.1 * initial
    assert torch.equal(model(x).argmax(-1), y)


@pytest.mark.parametrize("cls", LABELERS)
def test_learn_delayed_labels_without_teacher_at_inference(cls):
    # The last observation is blank; its label must come from the preceding input.
    bits = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    x = F.pad(2.0 * bits - 1.0, (0, 1)).unsqueeze(-1)
    y = bits[:, [0, 0, 1]]
    check_can_fit(cls(1, 12, 2), x, y)


def tiny_encoder():
    return nn.Sequential(nn.Linear(2, 3), nn.Sigmoid())


def test_attention_weights_use_additive_tanh_scores_over_time():
    model = ARTRBM(tiny_encoder(), n_hidden=3, n_classes=4, device="cpu").double()
    x = torch.randn(2, 5, 2, dtype=torch.double)
    h = model.encoder(x)
    proj = model.attention_projection
    scores = (h @ proj.weight.T + proj.bias).tanh() @ model.attention_score.weight.T
    mass = scores.squeeze(-1).exp()
    weights = model.attention_weights(x)
    assert weights.shape == (2, 5)
    torch.testing.assert_close(weights, mass / mass.sum(dim=1, keepdim=True))
    torch.testing.assert_close(model.attention_weights(x[:1, :1]), x.new_ones(1, 1))


def test_attention_classifies_one_weighted_mean_per_sequence():
    model = ARTRBM(tiny_encoder(), 3, 4).double()
    x = torch.randn(2, 5, 2, dtype=torch.double)
    logits = model(x)
    assert logits.shape == (2, 4)
    pooled = torch.einsum("bt,bth->bh", model.attention_weights(x), model.encoder(x))
    torch.testing.assert_close(logits, model.classifier(pooled))
    restored = ARTRBM(tiny_encoder(), 3, 4).to(dtype=torch.double)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(x), logits)


def test_sequence_ce_trains_the_encoder_attention_and_class_head():
    model = ARTRBM(tiny_encoder(), 3, 2)
    x = torch.tensor([[[1.0, 1.0], [-1.0, 0.0]], [[1.0, 0.0], [-1.0, 1.0]]])
    x = torch.cat((x, x.flip(1)))
    y = torch.tensor([1, 0, 1, 0])
    initial = model.loss(x, y)
    torch.testing.assert_close(initial, F.cross_entropy(model(x), y))
    initial.backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    check_can_fit(model, x, y)


@pytest.mark.parametrize("args", [(0, 3, 2), (2, -1, 2), (2, 3, 0), (False, 3, 2)])
def test_invalid_labeler_sizes(args):
    with pytest.raises(ValueError, match="positive integer"):
        SCRBM(*args)


@pytest.mark.parametrize("args", [(0, 2), (3, 0)])
def test_invalid_attention_sizes(args):
    with pytest.raises(ValueError, match="positive integer"):
        ARTRBM(tiny_encoder(), *args)


@pytest.mark.parametrize("shape", [(2, 2), (2, 0, 3), (0, 3, 3), (1, 2, 5)])
def test_labelers_require_nonempty_btv(shape):
    with pytest.raises(ValueError, match="batch, time"):
        SCRBM(3, 4, 2)(torch.empty(shape))


@pytest.mark.parametrize("x", [torch.full((1, 2, 2), torch.nan), torch.zeros(1, 2, 2).long()])
def test_reject_invalid_observations(x):
    for model in (SCRBM(2, 4, 2), ARTRBM(tiny_encoder(), 3, 2)):
        with pytest.raises(ValueError, match="finite"):
            model(x)


def test_attention_rejects_empty_sequences():
    with pytest.raises(ValueError, match="batch, time"):
        ARTRBM(tiny_encoder(), 3, 2)(torch.empty(2, 0, 2))


def test_attention_rejects_mismatched_hidden_states():
    with pytest.raises(ValueError, match="encoder"):
        ARTRBM(tiny_encoder(), 4, 2).attention_weights(torch.zeros(2, 5, 2))


@pytest.mark.parametrize(
    "labels", [torch.zeros(1, 3).long(), torch.zeros(2, 3), torch.full((2, 3), 2)]
)
def test_forbid_broadcast_or_invalid_teacher_labels(labels):
    with pytest.raises(ValueError, match="labels"):
        SCRBM(2, 3, 2)(torch.zeros(2, 3, 2), labels=labels)


@pytest.mark.parametrize(
    "labels", [torch.zeros(2, 3).long(), torch.zeros(2), torch.tensor([0, -100])]
)
def test_attention_requires_one_valid_index_per_sequence(labels):
    with pytest.raises(ValueError, match="labels"):
        ARTRBM(tiny_encoder(), 3, 2).loss(torch.zeros(2, 3, 2), labels)
