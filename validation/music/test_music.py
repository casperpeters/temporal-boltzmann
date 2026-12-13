"""Small independent checks. No external data or network needed."""

import json
import math
from pathlib import Path

import pytest
import torch

from temporal_boltzmann import LSTMRTRBM, RBM, RNNRBM, RTRBM

from . import run


def test_data_validation(tmp_path):
    path = tmp_path / "fake.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA"):
        run.load(path)
    roll = run.roll([[21, 108], [], [44]])
    assert roll.shape == (3, 88) and roll.sum() == 3
    assert roll[0, 0] == roll[0, -1] == roll[2, 23] == 1
    for bad in [[], [[109]], [[20]], [[60, 60]], [[60.0]], [[True]], [None]]:
        with pytest.raises(ValueError):
            run.roll(bad)
    with pytest.raises(ValueError, match="overlap"):
        run.disjoint({"train": [run.roll([[42], [40]])], "test": [run.roll([[47], [45]])]})
    # Looks like a global, but only the digest is ever evaluated here.
    with pytest.raises(ValueError, match="SHA"):
        run.verify_mirror(b"cmodule\nname\n.", {})


@pytest.mark.parametrize("kind", ["RBM", "one", "two", "RNN", "LSTM"])
def test_exact_vs_visible_enumeration_and_prefix_only(kind):
    torch.manual_seed(55)
    models = {
        "RBM": RBM(3, 2),
        "one": RTRBM(3, 2),
        "two": RTRBM(3, 2, visible_feedback=True),
        "RNN": RNNRBM(3, 2, memory_size=4),
        "LSTM": LSTMRTRBM(3, 2, memory_size=4),
    }
    model = models[kind].double()
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-1, 1)
    songs = [torch.eye(3, dtype=torch.double), torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.double)]
    ll, prob, _, _ = run.predict(model, songs)
    offset = 0
    for song in songs:
        for t in range(len(song)):
            cand = torch.tensor(
                [[i >> j & 1 for j in range(3)] for i in range(8)], dtype=torch.double
            )
            logp = model.log_prob(torch.cat((song[:t].expand(8, -1, -1), cand[:, None, :]), dim=1))
            target = (cand == song[t]).all(1)
            torch.testing.assert_close(
                ll[offset], logp.log_softmax(0)[target].squeeze(), atol=1e-10, rtol=0
            )
            torch.testing.assert_close(prob[offset], logp.softmax(0) @ cand, atol=1e-10, rtol=0)
            offset += 1
    # Perturb the current and later targets. Predictions through that time cannot change.
    edited = songs[0].clone()
    edited[1:] = 1 - edited[1:]
    _, other, _, _ = run.predict(model, [edited])
    torch.testing.assert_close(prob[:2], other[:2])
    with pytest.raises(ValueError):
        run.predict(model, [edited + 0.25])


def test_macro_and_pooled_and_repeat():
    p = [torch.tensor([[1.0, 0.0], [1.0, 0.0]]), torch.tensor([[0.0, 1.0]])]
    ll = torch.tensor([-1.0, -1.0, -4.0])
    prob = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    m = run.metrics(p, ll, prob)
    assert m["ll"] == pytest.approx(-2.5)
    assert m["ll_pooled"] == pytest.approx(-2.0)
    assert m["acc_pct"] == pytest.approx((100 / 3 + 100) / 2)
    assert m["acc_pooled_pct"] == pytest.approx(50.0)
    rep = run.controls(p, p)["previous"]
    assert rep["ll"] is None and rep["acc_pct"] == pytest.approx(25.0)
    assert rep["acc_pooled_pct"] == pytest.approx(100 / 3)


def test_exact_sampling_both_paths():
    # One fair active target, one independent false-positive opportunity:
    # E[TP]/E[union]=1/3; E[TP/union]=3/8.
    songs = [torch.tensor([[1.0, 0.0]], dtype=torch.double)]
    torch.manual_seed(55)
    model = RBM(2, 2).double()
    with torch.no_grad():
        model.W.zero_()
    m = run.metrics(songs, *run.predict(model, songs, draws=50000))
    assert m["acc_pct"] == pytest.approx(100 / 3)
    assert m["mc_song_pct"] == pytest.approx(37.5, abs=1.0)
    assert m["mc_frame_pct"] == pytest.approx(37.5, abs=1.0)
    model = RTRBM(2, 2, visible_feedback=True).double()
    m = run.metrics(songs * 2, *run.predict(model, songs * 2, draws=500))
    assert m["mc_se_pp"] > 0
    pair = [torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.double)]
    _, prob, tp, union = run.predict(model, pair, draws=50000)
    torch.testing.assert_close(tp.double().mean(1), prob[:, 0], atol=0.01, rtol=0)
    assert (union >= tp).all()


@pytest.mark.parametrize("model_type", [RTRBM, RNNRBM, LSTMRTRBM, "two"])
def test_masked_cd_matches_public_loss_and_gradient(model_type):
    m = RTRBM(3, 2, visible_feedback=True) if model_type == "two" else model_type(3, 2)
    x = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)
    x[1] = 1 - x[1]
    torch.manual_seed(97)
    ref = m.loss(x, k=2)
    expected = torch.autograd.grad(ref, tuple(m.parameters()))
    torch.manual_seed(97)
    obj = run.temporal_loss(m, list(x), k=2)
    actual = torch.autograd.grad(obj, tuple(m.parameters()))
    torch.testing.assert_close(obj, ref)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    # Padded positions must not change objective or random draws.
    songs = [x[0], x[1, :1]]
    tr = m._run(x)
    v, b, a = (torch.cat([y[0], y[1, :1]]) for y in (x, tr.hidden_bias, tr.visible_bias))
    torch.manual_seed(43)
    neg = m.units.chain(v, m.W, b, a, 2)
    target = (m.units.score(neg, m.W, b, a) - m.units.score(v, m.W, b, a)).mean()
    torch.manual_seed(43)
    torch.testing.assert_close(run.temporal_loss(m, songs, k=2), target)


def test_training_reproducibility_and_selection():
    songs = [torch.eye(3), torch.eye(3)[:2], torch.eye(3)[1:]]
    results = []
    for _ in range(2):
        base = run.pretrain_static(songs, 7, epochs=1)
        fitted, history = run.fit_temporal("RNNRBM", base, songs, songs, 7, checks=(1, 2), warmup=1)
        assert len(history["validation_ll"]) == 2
        assert isinstance(fitted, RNNRBM) and not torch.equal(fitted.W, base.W)
        val = run.evaluate(fitted, songs)
        assert val["ll"] == max(history["validation_ll"].values())
        results.append(val)
    assert results[0] == results[1]
    for name in ["RTRBM_one", "RTRBM_two", "LSTMRTRBM"]:
        model = run.initialize(name, base, 7)
        torch.testing.assert_close(model.W, base.W)
        torch.testing.assert_close(model.b_init, base.b)
        assert (model.A is not None) == (name == "RTRBM_two")


def test_pilot_needs_only_train_and_reports_all_models():
    report = run.experiment({"train": [torch.eye(3), torch.eye(3)[:2]]}, pilot=True)
    assert report["mode"] == "pilot_train_only"
    row = report["runs"][0]
    assert set(row["models"]) == {"RBM", *run.ARMS}
    for m in row["models"].values():
        assert m["score"]["ll"] < 0
        assert 0 <= m["score"]["acc_pct"] <= 100
    assert set(report["controls"]) == {"previous", "unigram", "note_markov"}
    stats = run.summarize([row, row])
    assert stats["RNNRBM"]["ll"]["sd"] == 0.0
    two = row["models"]["RTRBM_two"]["score"]["ll"]
    one = row["models"]["RTRBM_one"]["score"]["ll"]
    assert stats["RTRBM_two - RTRBM_one"]["ll"]["mean"] == pytest.approx(two - one)


def test_note_controls_use_training_transitions_and_reset():
    train = [torch.tensor([[1.0], [0.0]]), torch.tensor([[1.0], [1.0]])]
    songs = [torch.tensor([[1.0], [1.0]]), torch.tensor([[1.0]])]
    out = run.controls(train, songs)
    # First-note p=2.5/3; given on, p=1.5/3; unconditional p=3.5/5.
    assert out["note_markov"]["ll_pooled"] == pytest.approx(
        (2 * math.log(2.5 / 3) + math.log(0.5)) / 3
    )
    assert out["unigram"]["ll"] == pytest.approx(math.log(3.5 / 5))


def test_frozen_report_is_complete_and_internally_consistent():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    assert data["mode"] == "test"
    assert data["data_sha256"] == run.DATA_SHA
    assert data["mirror_checked_sha256"] == run.MIRROR_SHA
    assert (data["score_pieces"], data["score_frames"]) == run.SPLITS["test"]
    assert [row["seed"] for row in data["runs"]] == list(run.SEEDS)
    for row in data["runs"]:
        assert set(row["models"]) == {"RBM", *run.ARMS}
        for name, model in row["models"].items():
            curve = {int(k): v for k, v in model["validation_ll"].items()}
            assert set(curve) == ({run.STATIC_EPOCHS} if name == "RBM" else set(run.CHECKS))
            assert model["epoch"] == max(curve, key=curve.get)
            assert all(math.isfinite(x) for x in model["score"].values())
            assert model["score"]["ll"] < 0 and 0 <= model["score"]["acc_pct"] <= 100
    summary = run.summarize(data["runs"])
    assert summary.keys() == data["summary"].keys()
    for key, metrics in summary.items():
        for measure, values in metrics.items():
            assert data["summary"][key][measure] == pytest.approx(values, abs=1e-12, rel=0)
