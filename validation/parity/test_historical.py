import pytest
import torch

from temporal_boltzmann import RTRBM

from .historical import load_reference, matched_gradient


def test_refuses_unverified_python(tmp_path):
    p = tmp_path / "zebrafish_rtrbm/models"
    p.mkdir(parents=True)
    (p / "RTRBM.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError):
        load_reference(tmp_path)


def test_fixed_draw_identity_at_cd_state_zero():
    m = RTRBM(3, 2).double()
    v = torch.ones(2, 4, 3, dtype=torch.double)
    h = torch.zeros(2, 4, 1, 2, dtype=torch.double)
    # With one state, only the legacy sampled-minus-expected W term remains.
    g = matched_gradient(m, v, v.unsqueeze(2), h)
    torch.testing.assert_close(g[0], torch.einsum("bth,btv->hv", m(v), v) / len(v))
    for t in g[1:]:
        torch.testing.assert_close(t, torch.zeros_like(t))


def test_forced_previous_state_isolates_arithmetic():
    from .drift import forced

    m = RTRBM(3, 2)
    x = torch.randint(2, (3, 6, 3)).float()
    r = m(x).detach()
    torch.testing.assert_close(forced(m, x, r), r)
    altered = r.clone()
    altered[:, 1] = 1 - altered[:, 1]
    result = forced(m, x, altered)
    assert not torch.equal(result[:, 2], r[:, 2])
    torch.testing.assert_close(result[:, 3:], r[:, 3:])


def test_reset_windows_retain_all_observations_and_original_batch_size():
    from .drift import reset_filter

    m = RTRBM(3, 2)
    x = torch.randint(2, (3, 11, 3)).float()
    seen = []

    def apply(block):
        seen.append(block.shape)
        return m(block)

    joined = reset_filter(apply, x, 4)
    assert seen == [(3, 4, 3), (3, 4, 3), (3, 3, 3)]
    assert joined.shape == (3, 11, 2)
    for t in (0, 4, 8):
        torch.testing.assert_close(joined[:, t], m(x[:, t : t + 1])[:, 0])
    torch.testing.assert_close(reset_filter(apply, x, 11), m(x))


def test_loader_isolates_pinned_files_from_unrelated_imports(tmp_path, monkeypatch):
    import hashlib
    import sys

    from . import historical

    root = tmp_path / "zebrafish_rtrbm"
    for sub in ("models", "utils", ""):
        (root / sub).mkdir(parents=True, exist_ok=True)
        (root / sub / "__init__.py").write_text("")
    source = b"from ..utils.lr_scheduler import marker\nRTRBM=marker\n"
    helper = b"marker=123\n"
    files = {"models/RTRBM.py": source, "utils/lr_scheduler.py": helper}
    for name, value in files.items():
        (root / name).write_bytes(value)
    shadow = root / "models/RTRBM"
    shadow.mkdir()
    (shadow / "__init__.py").write_text('raise RuntimeError("imported a shadow package")')
    monkeypatch.setattr(
        historical,
        "SOURCE_DIGESTS",
        {key: hashlib.sha256(raw).hexdigest() for key, raw in files.items()},
    )
    before = set(sys.modules)
    try:
        assert load_reference(tmp_path) == 123
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] == "zebrafish_rtrbm":
                sys.modules.pop(name)
