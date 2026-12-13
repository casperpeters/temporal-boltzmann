import json

import pytest
import torch

from . import run as m


def test_subject_manifest_and_corruption(tmp_path):
    assert len(m.TRAIN) == 31 and not set(m.TRAIN).intersection(m.TEST.values())
    assert m.TEST == {"walk": 34, "run": 26}
    assert set(m.TRAIN) | set(m.TEST.values()) == set(range(1, 35)) - {27}
    assert len(set(m.DIGESTS.values())) == 33
    assert set(m.DIGESTS) == {f"35_{i:02}.amc" for i in [*m.TRAIN, *m.TEST.values()]}
    (tmp_path / "35_01.amc").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        m.read_trial(tmp_path, 1)


def test_parser_order_integrity_and_finiteness():
    frame = "".join(name + " 2" * width + "\n" for name, width in m.SCHEMA.items())
    data = ":FULLY-SPECIFIED\n:DEGREES\n1\n" + frame + "2\n" + frame
    x = m.parse(data)
    assert x.shape == (2, 62) and x.eq(2).all()
    for bad in (
        data.replace("root", "head", 1),
        data.replace(" 2", " nan", 1),
        data.replace("\n2\n", "\n3\n"),
        data[:-7],
        data.replace(":DEGREES", ":RADIANS"),
    ):
        with pytest.raises(ValueError):
            m.parse(bad)


def test_train_only_stats_stride_and_groups():
    a = torch.arange(10, dtype=torch.float64)[:, None].expand(-1, 62).clone()
    a[:, 33] = 3
    z = m.scaler([a])
    x = z(a)
    assert x.shape == (3, 58) and x[:, 31].eq(0).all()
    assert x[:, 0].tolist() == pytest.approx([-(1.5**0.5), 0, 1.5**0.5])
    assert z(a + 100)[0, 0] > 20
    assert len(set(m.GROUPS)) == 27 and len(m.GROUPS) == 58 and m.CAPTURED.sum() == 52
    assert m.GROUPS[:6] == [0] * 6 and m.GROUPS[-1] == 26


@pytest.mark.parametrize(
    "arm",
    [
        "GaussianRTRBM",
        "SSRTRBM",
        "SSSRTRBM",
        "SSSRTRBM_single",
        "SRTRBM",
        "RTVarianceGaussianRBM",
        "VarianceGaussianRTRBM",
        "RTGBRBM",
        "RNN",
    ],
)
def test_learning_and_configuration(arm):
    start = m.make(arm, 7)
    model = m.fit(arm, [torch.randn(n, 58) for n in (3, 5, 4, 6, 2)], 7, epochs=1)
    assert all(p.isfinite().all() for p in model.parameters())
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), start.parameters()))
    if arm == "RNN":
        assert model(torch.randn(1, 2, 58)).shape == (1, 2, 58)
        return
    assert model.n_hidden == 580 and model.visible == "gaussian"
    if model.hidden == "spike_slab":
        assert not model.units.log_alpha.requires_grad and model.units.alpha == 1
        assert model.a.eq(0).all()
    if model.recurrence == "structured":
        g = model.memory.graph
        assert torch.equal(g.hg, g.vg.repeat_interleave(10))
        assert g().size(0) == (58 if arm.endswith("single") else 27)
        assert (g.logits != 0).any()


def test_padded_cd_matches_single_sequence_losses_and_gradients():
    model = m.tb.SSSRTRBM(3, 6)
    x = [torch.randn(t, 3) for t in (3, 2)]
    torch.manual_seed(4)
    loss = m.batch_loss(model, x, 1, 0)
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    torch.manual_seed(4)
    # Use one RNG draw for the same flattened set of real rows, no padding.
    a, b, w = [], [], None
    for v in x:
        tr = model._run(v[None])
        a.append(tr.visible_bias[0])
        b.append(tr.hidden_bias[0])
        w = tr.weights
    v, a, b = torch.cat(x), torch.cat(a), torch.cat(b)
    neg = model.units.chain(v, w, b, a, 1)
    expected = (model.units.score(neg, w, b, a) - model.units.score(v, w, b, a)).mean()
    expected.backward()
    torch.testing.assert_close(loss, expected)
    for p, g in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-5)


def test_cd10_matches_library():
    model = m.tb.GaussianRTRBM(3, 7)
    x = torch.randn(2, 9, 3)
    torch.manual_seed(5)
    result = m.batch_loss(model, list(x), 10, 0)
    torch.manual_seed(5)
    torch.testing.assert_close(result, model.loss(x, k=10))


@pytest.mark.parametrize(
    "arm", ["SSRTRBM", "SSSRTRBM_single", "SRTRBM", "RTVarianceGaussianRBM", "RTGBRBM"]
)
def test_rolling_prefix_no_leakage_and_library_zero_start(arm):
    model = m.make(arm, 7)
    x = torch.randn(5, 58)
    obs = x[:-1]
    for warm in [False, True]:
        torch.manual_seed(8)
        draws = m.predict(model, obs, 3, warm)
        assert draws.shape == (3, 4, 58)
        obs2 = obs.clone()
        obs2[2:] += 100
        torch.manual_seed(8)
        torch.testing.assert_close(draws[:, :2], m.predict(model, obs2, 3, warm)[:, :2])
    torch.manual_seed(17)
    pred = m.predict(model, obs, 1, False)
    for t in range(1, len(x)):
        torch.manual_seed(17)
        short = m.predict(model, obs[:t], 1, False)
        # Full public library forecast for this prefix, paired after checking
        # causality above. For a single origin the RNG shape is identical.
        if t == 1:
            torch.manual_seed(17)
            torch.testing.assert_close(short, model.forecast(obs[:t][None], 1, k=1))
        tr = model._run(obs[:t][None])
        _, u = model._weights()
        torch.testing.assert_close(m.next_bias(model, obs)[t - 1], model.b + tr.means[0, -1] @ u.T)
    assert torch.isfinite(pred).all()


def test_score_draw_then_average_and_controls():
    target = torch.zeros(2, 58)
    p = torch.zeros(2, 2, 58)
    p[0, 0, :2] = torch.tensor([3.0, 4.0])
    p[1, 0, :2] = -p[0, 0, :2]
    metrics = m.score(p, target)
    assert metrics["sse"] == 12.5 and metrics["mean_sse"] == 0 and metrics["l2"] == 2.5
    with pytest.raises(ValueError):
        m.score(p[:, :1], target)
    with pytest.raises(ValueError):
        m.score(p.fill_(float("nan")), target)
    train = [torch.tensor([[2.0], [3.0]]), torch.tensor([[1.0], [4.0]])]
    weight = m.ridge(train)
    assert weight.item() == pytest.approx(10 / 6)
    x = torch.tensor([[1.0], [2.0], [4.0]])
    controls = m.controls(x, weight)
    assert torch.equal(controls["no_motion"], x)
    assert controls["velocity"].flatten().tolist() == [1, 3, 6]


def test_rules_match_library_even_when_a_rule_fires():
    model = m.tb.RTGBRBM(2, 2)
    with torch.no_grad():
        model.U.fill_(10)
        model.b_init.fill_(10)
    obs = torch.ones(3, 2)
    pred, hits = m.rule_predictions(model, obs, 4)
    assert hits == 6
    for t in range(3):
        torch.testing.assert_close(
            pred[:, t], model.rule_forecast(obs[: t + 1].expand(4, -1, -1), 1)[:, 0]
        )


def test_pilot_never_reads_test_and_seed_run_has_every_score(monkeypatch, tmp_path):
    seen = []

    def fixture(folder, i):
        seen.append(i)
        return torch.randn(10, 62, generator=torch.Generator().manual_seed(i), dtype=torch.float64)

    monkeypatch.setattr(m, "read_trial", fixture)
    monkeypatch.setattr(m, "EPOCHS", 1)
    monkeypatch.setattr(m, "DRAWS", 4)
    monkeypatch.setattr(m, "ARMS", ("RTGBRBM", "RNN"))
    assert m.experiment(tmp_path, 11, pilot=True) is None
    assert seen == list(m.TRAIN)
    results = m.experiment(tmp_path, 11, pilot=False)
    for key in m.TEST:
        row = results["heldout"][key]
        assert row["frames"] == 3 and row["targets"] == 2 and row["trial"] == m.TEST[key]
        assert set(row["scores"]) == {
            "train_mean",
            "no_motion",
            "velocity",
            "ridge",
            "RTGBRBM",
            "RTGBRBM_zero",
            "RTGBRBM_rules",
            "RNN",
        }
        assert row["rule_hits"] >= 0
    assert results["seed"] == 11 and results["train_frames"] == 93


def test_equivalent_probabilistic_arms_are_paired():
    train = [torch.randn(7, 58), torch.randn(9, 58)]
    a, b = (m.fit(arm, train, 11, 1) for arm in ("VarianceGaussianRTRBM", "RTGBRBM"))
    for left, right in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("gait", ["walk", "run"])
@pytest.mark.parametrize("hits", [None, -1, 0.5, True, "0"])
def test_report_rejects_missing_or_invalid_rule_hits(tmp_path, gait, hits):
    from . import report

    runs = report.load(m.HERE / "results")
    row = runs[-1]["heldout"][gait]
    if hits is None:
        del row["rule_hits"]
    else:
        row["rule_hits"] = hits
    for run in runs:
        (tmp_path / f"seed_{run['seed']}.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="rule_hits"):
        report.load(tmp_path)


def test_published_results_integrity_and_summary():
    from . import report

    runs = report.load(m.HERE / "results")
    assert tuple(run["seed"] for run in runs) == m.SEEDS
    assert all(run["train_trials"] == list(m.TRAIN) for run in runs)
    assert all(run["epochs"] == m.EPOCHS and run["draws"] == m.DRAWS for run in runs)
    for gait in m.TEST:
        for arm in m.ARMS:
            mean, sd = report.stats(runs, gait, arm, "sse")
            assert mean > 0 and sd >= 0
    assert len(report.table(runs).splitlines()) == 16
