import pytest
import torch

from temporal_boltzmann.core import RTRBM
from temporal_boltzmann.evaluation import lagged_moment, score_forecast, synthetic_chain


def test_statistics_never_bridge_examples():
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]])
    torch.testing.assert_close(lagged_moment(x, 1), torch.tensor([[0.0, 0.5], [0.0, 0.0]]))
    torch.testing.assert_close(lagged_moment(x, 0), x.flatten(0, 1).T @ x.flatten(0, 1) / 4)
    with pytest.raises(ValueError):
        lagged_moment(x, 2)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.bool, torch.float16, torch.bfloat16, torch.float64]
)
def test_lagged_moment_accumulation_dtype(dtype):
    x = torch.ones(1, 257, 1, dtype=dtype)
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    torch.testing.assert_close(lagged_moment(x, 1), torch.ones(1, 1, dtype=expected_dtype))


def test_chain_and_heldout_score():
    x = synthetic_chain(10, 6, 3, seed=1, flip=0.0)
    assert torch.equal(x[:, 0].roll(1, -1), x[:, 1])
    m = RTRBM(3, 3)
    m.fit(x[:6], epochs=1)
    torch.manual_seed(0)
    result = score_forecast(m, x[6:], prefix=3, draws=4, k=3)
    assert result.shape == (3,) and (result <= 1).all()
    for i in [0, 6]:
        with pytest.raises(ValueError):
            score_forecast(m, x, prefix=i)
