import torch

from temporal_boltzmann.deep import RTDBN, AdaptiveRTDBN, DenoisingRTDBN


def test_learning_and_pooling():
    m = RTDBN(3, [5, 2], visible="gaussian", learn_variance=True)
    x = torch.randn(7, 4, 3)
    before = [l.W.clone() for l in m.layers]
    result = m.fit(x, epochs=2, batch_size=4)
    assert all(len(h) == 2 for h in result)
    assert all(not torch.equal(p, l.W) for p, l in zip(before, m.layers))
    torch.testing.assert_close(m.encode(x), m(x).mean(1))
    assert m(x).shape == (7, 4, 2)
    assert m.reconstruct(x).shape == x.shape


def test_adaptive_generation_pruning_and_depth():
    torch.manual_seed(2)
    x = torch.rand(6, 5, 4).round()
    m = AdaptiveRTDBN(4, [3]).double()
    x = x.double()
    stats = m.adapt(
        x,
        epochs=2,
        split_threshold=0,
        prune_threshold=0,
        depth_change=0,
        depth_error=0,
        max_layers=2,
    )
    assert stats["split"] and stats["added_layer"]
    assert m.layers[0].n_hidden == 4 and m.layers[1].n_visible == 4
    assert m(x).isfinite().all()
    stats = m.adapt(x, epochs=2, prune_threshold=1)
    assert stats["pruned"] > 0 and m(x).size(-1) == 1
    assert m.layers[0].recurrence == "rnn"


def test_denoising_fits_clean_targets():
    torch.manual_seed(19)
    m = DenoisingRTDBN(4, [6, 3])
    x = torch.ones(8, 5, 4)
    before = m.reconstruct(x).detach()
    losses = m.denoise_fit(x, epochs=8, lr=0.05, corruption=0.2)
    assert losses[-1] < losses[0] and m.reconstruct(x).mean() > before.mean()
    assert all(l.W.grad is not None for l in m.layers)


def test_adaptive_checkpoint_round_trip_after_splitting():
    x = torch.rand(3, 5, 4).round()
    m = AdaptiveRTDBN(4, [3])
    m.adapt(x, epochs=2, split_threshold=0)
    restored = AdaptiveRTDBN(**m.config())
    restored.load_state_dict(m.state_dict())
    torch.testing.assert_close(restored(x), m(x))


def test_denoising_rejects_bad_learning_rates():
    import pytest

    with pytest.raises(ValueError):
        DenoisingRTDBN(2, [2]).denoise_fit(torch.ones(1, 2, 2), lr=float("inf"))
