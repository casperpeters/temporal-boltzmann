# Fish 4 and 7: two different questions

1. Do the archive and library agree **with the same fitted parameters**, at the original visible and hidden dimensions? See [numerical comparison](../parity/README.md). These are not prospective prediction scores.
2. Do alternative **newly fitted** hidden laws predict unseen observations? See [protocol](PROTOCOL.md). These small exact models do not use released weights. This is a new benchmark on the recordings, not an eight-fish whole-brain replication.

## Reproduction

Run from the checkout containing `validation/`, with the library installed. These scripts used Linux, Python 3.12.14, NumPy 2.5.5 and PyTorch 2.11.0+cpu. Allow several GB of disk and RAM for the archives and in-memory Deflate64/HDF5 extraction. No raw recording or model is included. The OSF files must be downloaded separately under the applicable data terms. Use fresh directories, not a path where you keep existing results.

```bash
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install h5py==3.16.0 zipfile-deflate64==0.2.0 tqdm==4.70.1
work=$(mktemp -d)
mkdir -p "$work/archives" "$work/out"
curl -fL https://osf.io/download/zvhwa/ -o "$work/archives/fish.zip"
curl -fL https://osf.io/download/6vtqb/ -o "$work/archives/validation4.zip"
curl -fL https://osf.io/download/66033e5afe44ca000f2b7473/ -o "$work/archives/validation7.zip"
python -B -m validation.fish.recordings "$work/archives" "$work/data"
python -B -m validation.fish.panel "$work/data" "$work/out/panel.json"
python -B -m validation.fish.ablation "$work/data" "$work/out/ablation.json"
```

[recordings.py](recordings.py) pins all three SHA-256 values, reads selected numeric storage by inspecting opcodes rather than unpickling objects, verifies offsets, shapes, strides, finite values and ZIP CRCs, then hashes packed binary frames. The original archived training frames match exactly the set from segments 1, 3, 4, 5, 8, 9 and 10 (3,500 and 5,250 unique frames). This checks the RTRBM inputs, **not** pretraining of archived static weights. In the new experiment the split is by time **within** fish. Segments 6 and 7 are adjacent; they are not independent replicates.

| Fish | Visible × hidden in archive | Window counts train / validation / test | Six selected columns (zero-based after label mask) |
|---|---|---|---|
| 4 | 43,439 × 200 | 300 / 50 / 150 | 15536, 26354, 19620, 17034, 19663, 13662 |
| 7 | 25,259 × 100 | 450 / 75 / 225 | 9350, 17958, 14026, 8317, 19099, 14008 |

## Scores

`predictive_nll` is the primary one-step negative log probability over positions 2–10. `nll` includes frame one and is checked against the public `log_prob`. `brier` averages squared marginal probability errors over neurons at positions 2–10. The scorer uses history-only biases or the full stochastic posterior prediction; perturbing a suffix cannot affect the predictions through its first frame. The Markov baseline uses a distinct two-state transition table per neuron. All three are minimized. `panel.json` contains validation and test rows separately. Report mean and sample SD over optimization seeds, not confidence intervals. The pooled control is weighted by frames, not equally by animal. Known fish IDs and rank-ordered columns test a covariate interface, not alignment across brains.

**Exploratory follow-up:** after seeing the primary panel results we added an ablation freezing both dReLU half-potentials at their standard Gaussian initialization versus learning them. Gaussian here refers to *hidden* units, not Gaussian observations. The same seeds and optimizer were run again. For each ten-frame window, give the first six frames and predict the following four without observing them. The first forecast is exact. Later marginal forecasts average over 32 sampled histories, sampling from normalized 64-state probabilities and integrating each terminal frame. The Markov control is propagated analytically. This is not a new held-out dataset. The horizon Brier scores are separate from the rolling one-step score.
