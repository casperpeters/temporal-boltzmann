# Scientific validation · Temporal Boltzmann

These experiments evaluate the **unchanged [v0.1.0-alpha library](https://github.com/casperpeters/temporal-boltzmann/tree/8b324a2eb1993bca0035a32e5ec394b024f29221)**. They are separate from that release. We found two important limits: long FP32 trajectories can disagree even when single steps match, and our runs on music and motion **did not reproduce published performance**.

## What the experiments establish

| Question | Measured result | Evidence and procedure |
|---|---|---|
| Do the original and new RTRBMs agree? | Yes for short filters and a matched CD estimator. No for the native training statistics. The largest matched one-step SGD difference was 5.96e−8; the unmodified final-state gradient differed by up to 1.786. | [Numerical comparison](parity/README.md) · [10 paired checks](results/historical.json) |
| Can CPU and GPU be interchanged? | All 72 short deterministic checks passed. For Fish 7, long FP32 filters differed by up to **0.991** between CPU and CUDA. FP64 reduced this to 1.65e−9. | [Device cases](results/devices.json) · [sequence and reset diagnostics](results/drift.json) |
| Does joint dReLU training help? | On both six-neuron panels, full dReLU beat full binary but **diagonal dReLU beat full dReLU**. Fitting the dReLU half-potentials did not consistently beat a fixed Gaussian hidden law. | [Panel results](fish/RESULTS.md) · [protocol](fish/PROTOCOL.md) · [data preparation](fish/README.md) |
| Can the models predict music? | On 77 JSB test pieces, RNNRBM had the highest fitted log likelihood (−6.625 nats/frame). Its 20.88% expected-count accuracy trailed copying the preceding frame (21.78%). Copy assigns zero probability to changes. | [JSB Chorales](music/README.md) · [scores](music/results.json) |
| Can they predict motion? | On subject 35, ridge beat persistence on walk/run point SSE (4.20 / 18.33 vs 5.79 / 27.26). No RBM beat persistence, even after averaging 200 draws before scoring. No extracted rule matched. | [CMU motion](motion/README.md) · [scores](motion/results/) |
| How good are the sequence classifiers and frozen encoders? | On 3,498 PenDigits test traces, input-gated SCRBM reached 97.54% accuracy versus 97.74% for 1-NN. All trained deep encoders scored below their random-feature controls. | [PenDigits](recognition/README.md) · [scores](recognition/results.json) |
| Does the field head improve noisy labels? | On 1,797 OptDigits images, first-view foreground IoU rose from 68.26% to 73.96%. At view three simple averaging won, 83.13% vs 74.54%. This is a static-image component test, not a video model. | [OptDigits](recognition/README.md) · [protocol](recognition/PROTOCOL.md) |

Every fitted data benchmark uses three seeds. The linked tables report variation across runs of the **same split**. Repeating an initialization does not provide another animal, subject or corpus. No raw records, weights or external source trees are bundled.

## Two different zebrafish experiments

**Checkpoint replay.** We compared the original implementation with the alpha using the published checkpoint archive and two full-dimensional recordings.[1][2]
Fish 4 and 7 had 43,439 and 25,259 retained channels, respectively.[3][4]
The historical code includes the observed frame at CD state zero and uses paired sampled products.[1] A diagnostic adapter matched those choices without modifying the library. It does not make the alpha's ordinary optimizer reproduce the historical training trajectory.

The most consequential difference appeared in Fish 7. With the same prior state, FP32 outputs differed by at most 7.81e−6. When each implementation propagated its own means over 750 observed frames the maximum rose to 0.941. FP64 brought it down to 4.67e−9. **Check precision at the intended sequence length**, not just on a small fixture. These are filtering discrepancies, not forecast errors.

**New fits.** The paper used cRBM initialization.[5] Here we trained from scratch or transferred newly fitted spatial weights, selecting six high-variance channels per fish using only training data. The small panels allow exact normalization over 64 states. No historical weights enter these predictions.

| Hidden state and recurrence | Fish 4 | Fish 7 |
|---|---:|---:|
| Binary, full | 3.341 | 2.782 |
| Binary, diagonal | 3.126 | 2.712 |
| Learned dReLU, full | 2.857 | 2.407 |
| Learned dReLU, diagonal | **2.548** | **2.254** |
| Fixed Gaussian, diagonal (post hoc) | 2.540 | 2.308 |

Mean held-out one-step negative log likelihood in nats per joint frame; lower is better. Bold marks the best of these primary arms, excluding the follow-up. The diagonal dReLU advantage over full dReLU held in every seed × test segment comparison. A diagonal recurrent matrix can still mix neurons through the spatial weights. Neither a biological connectivity claim nor a whole-brain reproduction follows from these panels.

![Exact one-step NLL and four-horizon prediction errors by fish and model](fish/prediction.png)

## What was and was not reproduced

- **Music:** the 2012 JSB reference is −6.35 / 30.17% for RTRBM and −6.27 / 33.12% for RNN-RBM.[6] The later LSTM-RTRBM reference is −4.72 / 35.22%.[8] Our two-bias RTRBM scored −7.507 / 15.33% and LSTMRTRBM −7.377 / 17.68%. We used the complete split but reduced hidden width for exact likelihood, changed optimization and could not confirm the original accuracy reduction. The score gaps are descriptive, not isolated architecture effects.
- **Motion:** the reference grouped spike-and-slab walk/run errors were 8.13 / 5.88.[7] We used 31 training and two held-out trials, but the original test IDs and precise error reduction were not established. We kept 58 channels, not 58 varying joint angles. Our grouped model scored 45.60 / 238.40 for individual draws and 27.50 / 194.88 for point forecasts. Do not equate these measures with the published error.
- **Coverage:** [the executable crosswalk](benchmarks.py) links all 36 device configurations to real-data results, including the continuous law *inside* its model and field refinement as a component. Some tags share an implementation or a result. This is not a count of independent algorithms or replications. See the [paper-to-code map](../docs/coverage.md) for architectural deviations.

## Verify or rerun

Use the checkout containing this directory, **not** a checkout of the older alpha tag. From the repository root, create a Python 3.12 environment. Install a PyTorch build suitable for your hardware first. CPU benchmark runs used Python 3.12.14, PyTorch 2.11.0+cpu, NumPy 2.5.5 and a single thread per process. CUDA comparisons used PyTorch 2.11.0+cu128 on an RTX 5080. The figure used Matplotlib 3.11.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test,notebooks]'
make check
make validation
python -m validation.motion.report
```

The offline checks exercise small fixtures, recompute summaries, check result grids and list the configuration-to-task mapping. CPU-only runs skip the live CUDA test. CI does not download the datasets or refit the models. For full runs, use the commands in each task directory above, with fresh output paths outside the checkout. The fish archive conversion needs additional packages; the CUDA commands need a separate CUDA-enabled environment. The runners use internal APIs specific to this library revision.

The numbered references below apply to this page. Each benchmark page lists its own dataset and paper sources.

## Sources

[1] https://github.com/benglitz/Zebrafish_RTRBM/blob/de1dec66151af5440d79141fb9d122367ed1a3bd/zebrafish_rtrbm/models/RTRBM.py — Quiroz Monnens and Peters, archived RTRBM implementation
[2] https://osf.io/download/zvhwa — Figure 3 zebrafish checkpoint archive
[3] https://osf.io/download/6vtqb — Fish 4 recording, 20180913
[4] https://osf.io/download/66033e5afe44ca000f2b7473 — Fish 7 recording, 20190102
[5] https://elifesciences.org/articles/98489 — Quiroz Monnens et al., eLife (2024)
[6] https://icml.cc/2012/papers/590.pdf — Boulanger-Lewandowski et al., ICML (2012)
[7] https://proceedings.mlr.press/v32/mittelman14.pdf — Mittelman et al., ICML (2014)
[8] https://ml.cs.tsinghua.edu.cn/~jun/pub/lstm-music.pdf — Lyu et al., ACM Multimedia (2015)
