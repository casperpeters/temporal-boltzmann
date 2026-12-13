"""A reproducible, tiny synthetic benchmark; no real data or external services."""

import torch

from temporal_boltzmann.core import RTRBM
from temporal_boltzmann.evaluation import score_forecast, synthetic_chain


def main():
    torch.set_num_threads(1)
    train = synthetic_chain(64, 7, 3, seed=24)
    test = synthetic_chain(48, 7, 3, seed=25)
    print("model         train NLL     test NLL    forecast MSE (steps 1, 2, 3)")
    for mode in ("none", "diagonal", "linear"):
        torch.manual_seed(7)
        m = RTRBM(3, 8, recurrence=mode)
        torch.manual_seed(17)
        m.fit(train, method="exact", epochs=60, lr=0.05, batch_size=32)
        with torch.no_grad():
            train_nll = m.loss(train, method="exact").item()
            test_nll = m.loss(test, method="exact").item()
            torch.manual_seed(37)
            mse = score_forecast(m, test, prefix=4, draws=64, k=20)
            print(
                f"{mode:10}  {train_nll:10.4f}   {test_nll:10.4f}    {[round(x, 4) for x in mse.tolist()]}"
            )


if __name__ == "__main__":
    main()
