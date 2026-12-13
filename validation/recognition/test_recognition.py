"""Offline checks; no downloads or held-out files required."""

import pytest
import torch

from . import run


def test_parse_features_and_keep_labels_separate():
    row = b"0,100,25,50,100,0,50,50,10,0,0,0,0,0,34,11,7\n"
    coords, y = run.parse(row, 1, 16, 100)
    x = run.trajectory(coords)
    assert x.shape == (1, 8, 4)
    assert y.dtype == torch.long and y.tolist() == [7]
    torch.testing.assert_close(x[0, :2], torch.tensor([[0, 1, 0.5, 0.5], [0.25, 0.5, 0.625, 0.25]]))
    assert torch.equal(x, run.trajectory(run.parse(row.replace(b",7", b",3"), 1, 16, 100)[0]))
    for bad in (
        row * 2,
        row.replace(b"100", b"101"),
        row.replace(b",7", b",10"),
        b"not,a,digit",
        b"0,2",
    ):
        with pytest.raises(ValueError):
            run.parse(bad, 1, 16, 100)


def test_cache_pins_archive_and_rejects_split_overlap(tmp_path):
    (tmp_path / "optdigits.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        run.load(tmp_path, "optdigits", pilot=True)
    a = torch.eye(3)
    with pytest.raises(ValueError, match="overlap"):
        run.check_disjoint(a, a[1:])
    run.check_disjoint(a, 2 * a)


def test_probe_train_only_and_nearest():
    train, y = torch.eye(10), torch.arange(10)
    test = train.flip(0)
    scores = run.ridge(train, y, test)
    assert torch.equal(scores.argmax(1), y.flip(0))
    # Even extreme other test observations cannot affect training statistics.
    shifted = torch.cat((test, torch.full_like(test, 1000)))
    torch.testing.assert_close(scores, run.ridge(train, y, shifted)[:10])
    assert torch.equal(run.nearest(train, y, test), y.flip(0))
    truth = torch.cat((y, y[:2]))
    pred = torch.cat((y, torch.tensor([1, 1])))
    assert run.digit_metrics(pred, truth) == pytest.approx(
        {"accuracy": 11 / 12, "macro_recall": 0.95}
    )
    with pytest.raises(ValueError):
        run.checked(torch.tensor([float("nan")]), (1,))
    with pytest.raises(ValueError):
        run.checked(train, (10, 9))


@pytest.mark.parametrize(
    "name", ["RTDRBM", "SCRBM", "GatedSCRBM-input", "GatedSCRBM-output", "ARTRBM"]
)
def test_only_inputs_enter_recurrence_even_during_training(name):
    torch.manual_seed(13)
    x, y = torch.rand(12, 8, 4), torch.arange(12) % 10
    model = run.classifier(name)
    if name.startswith("Gated"):
        assert model.gate == name.split("-")[1]
    seen = []

    def audit(_, args, kwargs):
        assert len(args) == 1 and not kwargs
        seen.append(args[0].shape)

    model.register_forward_pre_hook(audit, with_kwargs=True)
    before = [p.detach().clone() for p in model.parameters()]
    run.fit_supervised(model, run.sequence_scores, x, y, 17, 1, 0.006)
    assert seen == [x.shape]
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), before))
    last = model(x)
    expected = last if name == "ARTRBM" else last[:, -1]
    torch.testing.assert_close(run.sequence_scores(model, x), expected)


@pytest.mark.parametrize("name", ["RTDBN", "AdaptiveRTDBN", "DenoisingRTDBN"])
def test_stack_training_and_frozen_probe(name):
    x = torch.rand(40, 8, 4)
    stack, details = run.encoder(name, x, 17, pilot=True)
    assert type(stack).__name__ == name and not stack.training
    assert not any(p.requires_grad for p in stack.parameters())
    assert len(stack.layers) == 2
    assert details["widths"][0] == 32
    if name == "AdaptiveRTDBN":
        assert details["adapt"]["split"] and details["widths"][1] == 17
    if name == "DenoisingRTDBN":
        assert details["denoise_mse"] > 0
    before = [p.clone() for p in stack.parameters()]
    scores = run.ridge(stack(x), torch.arange(len(x)) % 10, stack(x[:5]))
    assert scores.shape == (5, 10) and scores.isfinite().all()
    for p, q in zip(stack.parameters(), before):
        assert torch.equal(p, q)


def test_views_from_intensities_not_thresholded_targets():
    a = torch.full((2, 64), 0.50)
    b = torch.full((2, 64), 0.75)
    logits, masks = run.views(a, 123)
    assert masks.shape == (2, 3, 64) and masks.eq(1).all()
    assert logits.shape == (2, 3, 64, 2)
    assert not torch.equal(logits[:, 0], logits[:, 1])
    assert not torch.equal(logits, run.views(a, 124)[0])
    torch.testing.assert_close(logits, run.views(a, 123)[0])
    other, same_masks = run.views(b, 123)
    assert torch.equal(masks, same_masks)
    torch.testing.assert_close(
        other[..., 1] - logits[..., 1], torch.ones_like(masks, dtype=torch.float)
    )
    assert torch.equal(run.views(a - 1 / 16, 123)[1], torch.zeros_like(masks))


def test_spatial_scores_and_no_future_views():
    unaries, masks = run.views(torch.rand(6, 64), 100)
    for name in ("raw", "running-mean", "patch-bias", "RTDFHead"):
        logits = run.refine(name, unaries, masks, unaries, 17, pilot=True)
        altered = unaries.clone()
        altered[:, 1:] = 0
        other = run.refine(name, unaries, masks, altered, 17, pilot=True)
        torch.testing.assert_close(logits[:, 0], other[:, 0])
        if name == "running-mean":
            torch.testing.assert_close(logits[:, -1], unaries.mean(1))
    truth = torch.tensor([[1, 1, 0, 0]])
    scores = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    metrics = run.pixel_metrics(scores, truth)
    assert metrics["iou"] == pytest.approx(1 / 3)
    assert metrics["pixel_accuracy"] == 0.5 and metrics["ce_nats"] > 0


def test_tiny_end_to_end_and_summary():
    g = torch.Generator().manual_seed(7)

    def data(width):
        return (
            (torch.rand(30, width, generator=g), torch.arange(30) % 10),
            (torch.rand(10, width, generator=g), torch.arange(10)),
        )

    rows = run.benchmark(data(16), data(64), 17, pilot=True)
    assert len(rows) == 17
    assert all(row["seconds"] >= 0 for row in rows)
    assert all(not row["metrics"] for row in rows)
    a = {"model": "demo", "seed": 1, "metrics": {"score": 0.1}}
    b = {"model": "demo", "seed": 2, "metrics": {"score": 0.2}}
    summary = run.summarize([a, b])
    assert summary["demo"]["score"]["mean"] == pytest.approx(0.15)
    assert summary["demo"]["score"]["sd"] == pytest.approx(0.1 / 2**0.5)


def test_pilot_cannot_open_test_partition(tmp_path, monkeypatch):
    import hashlib
    from zipfile import ZipFile

    archive = tmp_path / "fixture.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("fixture.tra", b"0,1,3\n1,0,9\n")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setitem(run.ARCHIVES, "fixture", ("", digest, (2, 1), 2, 1))
    (x, y), (query, truth) = run.load(tmp_path, "fixture", pilot=True)
    assert torch.equal(x, query) and truth is None and y.tolist() == [3, 9]
    with pytest.raises(KeyError):
        run.load(tmp_path, "fixture", pilot=False)


def test_pilot_and_output_are_exclusive():
    with pytest.raises(SystemExit):
        run.main(["--cache", "ignored", "--pilot", "--output", "ignored"])
