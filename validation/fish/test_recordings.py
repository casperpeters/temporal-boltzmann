import numpy as np
import pytest

from .recordings import blocks, channels, verify_membership


def test_segments_and_training_only_selection():
    z = np.zeros((200, 8), dtype=bool)
    z[::2, :6] = 1
    z[21:40:2, 6:] = 1
    tr, va, te = blocks(z, 10)
    assert (tr.shape, va.shape, te.shape) == ((12, 10, 8), (2, 10, 8), (6, 10, 8))
    assert not tr[:, :, 6:].any() and not va[:, :, 6:].any() and te[:, :, 6:].any()
    assert set(channels(tr, 6)) == set(range(6))
    with pytest.raises(ValueError):
        blocks(z, 9)


def test_complementary_counts_keep_channel_order_at_cutoff():
    counts = [1500] * 5 + [1499, 1501]
    train = np.arange(3000)[:, None] < counts
    assert channels(train.reshape(300, 10, 7)).tolist() == [0, 1, 2, 3, 4, 5]


def test_archived_frame_check_rejects_reuse_and_holdout():
    raw = np.eye(100, dtype=bool)
    ids = np.r_[0:10, 20:50, 70:100]
    verify_membership(raw, raw[ids[::-1]])
    for i in [3, 15]:
        modified = ids.copy()
        modified[0] = i
        with pytest.raises(ValueError):
            verify_membership(raw, raw[modified])


def test_checksums_fail_closed(tmp_path):
    from .recordings import verify

    f = tmp_path / "a"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify(f, "0" * 64)
