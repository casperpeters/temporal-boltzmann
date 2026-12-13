# Subject 35: next-frame motion prediction

**Real-data adaptation, not a numerical replication.** All 33 CMU walk/run trials were used. A linear ridge predictor had the lowest error on both held-out trials. None of the Boltzmann models beat no motion, even when evaluated as point forecasts. The paper’s consistent advantage for spike-and-slab over Gaussian did not carry over to this split and scoring procedure.[1]

## Results

Lower is better. The first two columns are normalized squared error per frame averaged **after** scoring individual draws, then mean ± sample SD across three paired seeds. Point SSE scores the draw mean instead. Paired entries are **walk / run**. Published means are from Mittelman et al. (2014), Table 2.[1] Gaps are our primary score minus those numbers; these are arithmetic contrasts, **not like-for-like estimates** of replication error. The paper does not fully specify the forecast and reduction (see below). SD here measures seed sensitivity on the same recordings, not uncertainty over trials or subjects.

| Method | Walk SSE | Run SSE | Walk / run point SSE | Table 2 | Gap vs Table 2 |
|:--|--:|--:|--:|--:|--:|
| `no_motion` | 5.79 | 27.26 | 5.79 / 27.26 | — | — |
| `velocity` | 10.85 | 44.87 | 10.85 / 44.87 | — | — |
| `ridge` | 4.20 | 18.33 | 4.20 / 18.33 | — | — |
| `train_mean` | 45.25 | 282.48 | 45.25 / 282.48 | — | — |
| `RNN` | 4.46 ± 0.13 | 31.35 ± 0.71 | 4.46 / 31.35 | 21.67 / 19.05 | -17.21 / +12.30 |
| `GaussianRTRBM` | 83.25 ± 2.13 | 196.67 ± 0.88 | 22.35 / 136.03 | 14.41 / 10.91 | +68.84 / +185.76 |
| `SSRTRBM` | 40.93 ± 2.03 | 245.41 ± 1.81 | 25.12 / 198.04 | 8.45 / 6.22 | +32.48 / +239.19 |
| `SSSRTRBM_single` | 46.16 ± 1.11 | 239.23 ± 3.91 | 27.87 / 195.68 | 8.32 / 5.84 | +37.84 / +233.39 |
| `SSSRTRBM` | 45.60 ± 0.85 | 238.40 ± 4.04 | 27.50 / 194.88 | 8.13 / 5.88 | +37.47 / +232.52 |
| `SRTRBM` | 87.56 ± 1.40 | 219.90 ± 0.42 | 28.06 / 160.81 | — | — |
| `VarianceGaussianRTRBM` | 61.65 ± 1.91 | 177.03 ± 0.99 | 21.66 / 137.38 | — | — |
| `RTVarianceGaussianRBM` | 64.31 ± 1.10 | 190.73 ± 1.33 | 24.70 / 151.47 | — | — |
| `RTGBRBM` | 61.65 ± 1.91 | 177.03 ± 0.99 | 21.66 / 137.38 | — | — |
| `RTGBRBM_rules` | 45.31 ± 0.00 | 281.90 ± 0.03 | 45.31 / 281.90 | — | — |
- Relative to `GaussianRTRBM`, `SSRTRBM` reduced walk draw SSE by 42.33 but increased run SSE by 48.74. Grouping by body part versus `SSRTRBM` **increased** walk error by 4.67 ± 1.26 and **reduced** run error by 7.01 ± 2.96 (paired differences). Both directions held for all seeds. The point forecast from Gaussian beat all spike/slab arms on both trials.
- The zero-start sensitivity check gave walk/run draw SSE of 86.87 / 225.30 for Gaussian, 44.27 / 294.07 for `SSRTRBM` and 49.02 / 287.02 for grouped `SSSRTRBM`. Removing finger/thumb errors from the primary score still left persistence (4.57 / 24.03) ahead of all RBM variants. Every score, including alternate starts, is in [results](results/).
- `RTGBRBM` and `VarianceGaussianRTRBM` agreed exactly on the probabilistic forecasts. **Zero Boolean conjunctions matched** on both trials in all three fits, so the rule readout returned only the learned visible bias. This is not an independent generative win.
- Post-run diagnostic, without changing the split: the second `rhand` field alone contributes 113.30 to the run train-mean SSE of 282.48 and 7.69 to the run persistence SSE of 27.26. The held-out run is unusual on the pooled training scale. CMU also cautions about hand noise.[5] No outliers were removed.

## Data and split

Source: CMU Graphics Lab Motion Capture Database, subject 35, original 120 Hz AMC files indexed by CMU.[2] `run.py` requests `https://mocap.cs.cmu.edu/subjects/35/35_NN.amc`, with two-digit trial numbers. Walks 01–16 and 28–34, runs 17–26; excluded trial 27 (obstacle navigation).[2] No mirrored, generated or interpolated recordings. The 33 SHA-256 digests in [SHA256SUMS](SHA256SUMS) pin the exact bytes (8,976,699 bytes total). CMU omitted TLS intermediates during acquisition. HTTP downloads were cross-checked byte-for-byte against HTTPS with the missing issuer chain supplied locally and verified against system roots. On a certificate verification error the CLI can fall back to HTTP, but checks the pinned digest **before** caching or parsing, including on cache hits. An alternative is to place just those files from CMU's ASF/AMC archive in the cache.[3]

- **Train:** 31 complete trials, 10,646 raw frames, 2,674 after keeping AMC frame numbers 1, 5, 9, … within each trial (30 Hz). **Test:** highest-numbered walk (34: 415 → 104 frames, 103 scored transitions) and run (26: 138 → 35 frames, 34 transitions). These are our IDs, not recovered author IDs. All trials are from **one person**. No validation sweep or test-based model selection.
- The paper reports 58 nonconstant angles, 27 body parts and depicts finger nodes.[1] Raw AMC has **62 channels / 29 labels**, including three root translations. On our training trials the four clavicle channels vary only at numerical noise level (range below 1e−12); the two finger channels are exactly constant. Removing all six would give 56 rather than 58. To preserve the stated width and grouping, remove clavicles, retain all six root fields and center the constant finger fields with scale one. Thus **58 is not 58 varying angles**. Subtract frame-weighted training means and divide by training population SD after subsampling; use float64 for preprocessing and float32 for training.
- CMU says finger and thumb motion is not actually captured.[5] `sse52` also scores the same forecasts after excluding all six finger/thumb channels; not a separately trained model. No interpretation of finger dependencies is warranted.

## What was measured

Mittelman et al. §6.2/Table 2 uses normalized observations, one Gibbs iteration per time step and averages errors over 200 trials.[1] We use rolling **one-step prediction**. At each origin, condition on the true prefix ending at frame `t`, compute `b + U r[t]`, initialize the visible chain at frame `t`, draw hidden (and, where applicable, slab) then visible variables once, and compare to `t+1`. The true target is never a chain initializer. Reset between trials; no dropping endpoints except the first frame, which supplies the initial history. `_zero` is the alternative zero-start chain used by the library’s `forecast(..., k=1)`, with matched random seeds. A warm start carries a direct persistence signal beyond the recurrent state. Neither start guarantees equilibrium.

- Primary `sse`: mean over 200 draws and all origins of **the sum over channels** of squared standardized errors. No square root or division by 58. Point `mean_sse`: average the 200 predictions at each origin **before** taking squared error. `l2`: mean per-draw Euclidean distance. Deterministic controls are scored once. Accumulate in float64.
- §6.1 specifies squared error per frame for bouncing balls. §6.2 does not unambiguously define the motion norm, aggregation, initialization, visible noise treatment, or which trials are held out.[1] Our primary metric is an explicit interpretation, not a confirmed match. In particular with unit Gaussian conditional variance, sampling the final visible vector adds **58 expected SSE** before even considering hidden sampling or bias. This alone exceeds the paper's Gaussian scores. Comparing draw error with point baselines also penalizes predictive variance; use point SSE to compare point forecasts. These are not likelihoods.
- `no_motion` repeats the last frame. `velocity` extrapolates the last difference or repeats the first frame at the first origin. `train_mean` predicts zero. `ridge` regresses next on current frame using only within-training-trial pairs, unit L2 penalty and no intercept. `RNN` is an independently trained supervised one-layer tanh RNN with linear readout and next-frame MSE; the paper's RNN implementation is not assumed.

## Training and differences from the paper

See [the fixed protocol](PROTOCOL.md). All neural models use 580 hidden units, 30 epochs, Adam at 0.001, global gradient norm limit 5, and library initialization. Batches of four shuffled **whole trials** include the final partial batch (240 updates). Full-sequence backpropagation through observed histories, right padding only; exclude all padded rows before CD and loss reduction. No optimizer state crosses arms. Seeds 11/22/33 set initialization, with separate deterministic seed offsets for order, training draws and evaluation. Random-number consumption can differ by model. No early stopping. Epoch budget, batch size, seed scheme, optimizer and RNN details are our choices, not established paper settings.

- Gaussian CD-10 and spike/slab CD-1, fixed α = 1, ten hidden units per observed channel. `SSSRTRBM_single` uses one node per channel (β = 0.005), `SSSRTRBM` pools by AMC label (β = 0.01). These counts and coefficients follow §6.2.[1] `SRTRBM` uses `visible="gaussian"` and the grouped graph. The three structured arms learn shared directed masks, not prescribed skeletal edges.
- This uses the [alpha implementation](../../docs/generative.md), not the authors’ optimizer. In particular the graph has unit sigmoid slope rather than δ = 8, diagonal gates fixed at one and an off-diagonal penalty toward −3 added to the per-frame CD surrogate. Spike/slab Φ is tied to squared effective weights with a sufficient precision bound instead of freely fitted nonnegative entries (Eq. 28 / Algorithm 1); the additional linear visible field is fixed at zero. The library uses automatic differentiation through the observed recurrence, not a transcription of the paper's updates.[1][4]
- Extra variance arms use the **same CD-10 Adam schedule**, not application-specific or staged recipes. `VarianceGaussianRTRBM` learns log σ with standardized interactions; `RTVarianceGaussianRBM` learns direct σ with projection, distinct initialization and a learned initial hidden state. `RTGBRBM` shares the first model’s probabilistic family; it is trained separately and checked for paired equality. `RTGBRBM_rules` calls `rule_forecast` on each prefix. `rule_hits` counts matching conjunctions before sampling; when none match, the rule output is deterministic and one call suffices.

## Reproduce from repository root

Measured on the editable `temporal-boltzmann` 0.1.0a0 source at `8b324a2eb1993bca0035a32e5ec394b024f29221`, Python 3.12.14 and PyTorch 2.11.0+cpu. No extra core dependency; pytest and Ruff are in the test extras. Internal trace/weight APIs are version-specific. The CLI writes per-seed JSON, never recordings, weights or host paths, into the output directory. Set `TMPDIR` to a writable temporary directory first.

```sh
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
D="${TMPDIR:?}/tb2/motion"
.venv/bin/python -m pytest -q validation/motion
.venv/bin/ruff check validation/motion
.venv/bin/ruff format --check validation/motion
.venv/bin/python validation/motion/run.py --data "$D" --pilot
.venv/bin/python validation/motion/run.py --data "$D" --output "$D/replay"
.venv/bin/python validation/motion/report.py "$D/replay"
.venv/bin/python validation/motion/report.py  # shipped JSON, no network or retraining
```

The pilot does not read the held-out trials. `--seed 11`, `--seed 22` or `--seed 33` on the scoring command reruns a single arm set independently. Tests cover manifest integrity, AMC parsing, normalization, group assignment, padded CD/gradients, prefix causality, library parity, score reduction, controls, rule forecasts and completeness of the archived scores.

Measured time (cache populated, three independent single-threaded CPU processes in parallel, no GPU):

| Seed | Experiment wall, s | Process CPU, s |
|--:|--:|--:|
| 11 | 113.294 | 112.726 |
| 22 | 111.516 | 110.971 |
| 33 | 112.951 | 112.393 |

Total process CPU 336.090 s; longest parallel job about 115 s including Python startup. Excludes acquisition and train-only pilots.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.[5]

## Sources

[1] https://proceedings.mlr.press/v32/mittelman14.pdf
[2] https://mocap.cs.cmu.edu/search.php?subjectnumber=35
[3] https://mocap.cs.cmu.edu/faqs.php
[4] https://web.eecs.umich.edu/~honglak/icml2014_structured-rtrbm_supp.pdf
[5] https://mocap.cs.cmu.edu