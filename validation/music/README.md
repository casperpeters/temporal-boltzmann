# JSB Chorales: 88-note symbolic prediction

**Same prediction task and split, not a replication of the reported scores.**
The RNNRBM had the highest likelihood. No fitted model beat simply copying
the last frame on our expected-count accuracy measure. Copying, though,
gives any changed frame probability zero.

## Results — all 77 test pieces, 4,725 frames

[Machine results](results.json) include every seed, selected epoch, validation
LL, test metrics and paired differences. Higher is better. The primary
columns give mean ± sample SD across three seeds (deterministic controls
run once). LL is in nats per frame; ACC and sampled song ACC are percentages.

| Model | LL | ACC | Pooled LL | Pooled ACC | Sampled song ACC |
|---|---:|---:|---:|---:|---:|
| Static RBM | -8.452 ± 0.038 | 10.57 ± 0.38 | -8.541 | 10.46 | 10.60 |
| One-bias RTRBM | -7.767 ± 0.067 | 14.28 ± 0.16 | -7.829 | 14.20 | 14.31 |
| Two-bias RTRBM | -7.507 ± 0.062 | 15.33 ± 0.26 | -7.565 | 15.26 | 15.37 |
| RNNRBM | -6.625 ± 0.017 | 20.88 ± 0.05 | -6.680 | 20.76 | 20.91 |
| LSTMRTRBM | -7.377 ± 0.079 | 17.68 ± 0.89 | -7.450 | 17.53 | 17.72 |
| Note unigram | -11.003 | 10.37 | -11.060 | 10.27 | 10.38 |
| Note Markov | -10.427 | 13.29 | -10.435 | 13.24 | 13.33 |
| Copy previous | −∞ | 21.78 | −∞ | 21.98 | exact |

Adding the visible-bias path improved LL over one-bias RTRBM by
0.261 ± 0.013 and ACC by 1.05 ± 0.22 percentage points (paired seeds).
RNNRBM gained 0.882 ± 0.061 and 5.55 ± 0.24 points over two-bias RTRBM,
but trailed copy by 0.90 points. These are not controlled capacity effects:
RNNRBM has 17,116 parameters vs 1,968 for two-bias RTRBM, and receives
additional pretraining. Both RTRBMs selected the last checkpoint on all
seeds; longer training might help. SD measures training randomness on a
single fixed split, not uncertainty over new corpora.

**Paper comparison.** Table 1 of Boulanger-Lewandowski et al. for the
first three models[1]; Lyu et al. Table 1 only for LSTMRTRBM.[9] Deltas
are our primary means minus those references, not matched-estimator errors.

| Model | Paper LL | Paper ACC | Δ LL | Δ ACC (points) |
|---|---:|---:|---:|---:|
| Static RBM | -7.43 | 4.47 | -1.022 | +6.10 |
| Two-bias RTRBM | -6.35 | 30.17 | -1.157 | -14.84 |
| RNNRBM | -6.27 | 33.12 | -0.355 | -12.24 |
| LSTMRTRBM | -4.72 | 35.22 | -2.657 | -17.54 |

The pooled note-unigram LL rounds to the published −11.06, but its pooled
ACC is 10.27% vs 15.25%.[1] That LL agreement suggests reporting pooled
scores alongside the preselected song means; it does not establish ACC
parity. Even using the mean of individual frame ratios, RNNRBM scores
24.39%, not 33.12%. The sampled song ratios were within 0.05 points of the
expected-count ratios across all model runs (largest MC SE 0.026 points).
The exact original ACC implementation was not available. Width, training,
normalization and scoring all complicate direct comparison. The static
RBM's higher ACC despite lower LL is not evidence of superior modeling.

Single CPU thread: train-only CLI pilot 3.317 s wall, 3.305 s CPU;
full run 164.800 s wall, 164.090 s CPU, including data checks and scoring,
excluding downloads and interpreter startup.

## Protocol (before scoring)

- Fixed quarter-note JSON split, no exclusions or pitch transformations.
  No fitting on validation/test, no concatenation of recurrent histories.
  Include the first frame; reset between pieces. Validate digests, shapes,
  note ranges and source separation including constant pitch shifts.
- Primary: exact LL in nats/frame, averaged equally over pieces; ACC in %,
  Bay-style intersection over union using expected note counts per piece,
  then mean over pieces. Also report pooled LL and ACC, and Monte Carlo
  expected song-level and frame-level ratios. Use exact hidden enumeration
  for the predictions, never reconstruction or a chain started on the target.
- Frozen arms: previous frame (silence at start), smoothed note unigram,
  note Markov, static RBM, one- and two-bias RTRBM, RNNRBM, LSTMRTRBM.
  Three paired seeds 11, 23, 37; report mean and sample SD, paired differences.
  No test selection. Ten stochastic hidden units (exact partition); 64 units
  for separate memory. CD-5, shared 60-epoch static pretraining, 12-epoch RNN
  warmup only for RNNRBM, 45 full-sequence temporal epochs with best
  validation LL among epochs 15, 30 and 45. Train-only pilot for compute
  budgeting before the full run. See code for optimizer settings.


## Data and reproduction

This is the **symbolic** prediction task from §6, not transcription from
sound, free-running generation, or reproduction of the original optimizer.[1]
JSB Chorales contains 382 pieces; the quarter-note JSON release attributes
its split to Boulanger-Lewandowski et al.[3][5] Each frame is the set of
sounding MIDI pitches, not onsets or four labeled voices. Map MIDI 21–108
to columns 0–87, retaining silence and every supplied time step. There is
no additional key normalization, augmentation, thinning or window sampling.

| Split | Pieces | Frames | Active note entries |
|---|---:|---:|---:|
| train | 229 | 13,807 | 53,824 |
| valid | 76 | 4,602 | 17,811 |
| test | 77 | 4,725 | 18,367 |

All 382 full piano rolls are distinct, even up to a constant pitch shift.
This does not exclude similar melodies or alternate harmonizations; there
are no work/family IDs beyond the supplied pieces. The script rejects a
changed digest, split size, invalid frame, duplicate or transposed piece.

The JSON is the only input to model fitting. As an independent format
check, we compared it to the file distributed for Pyro.[2][4] The pinned
copy[8] agreed exactly, including order, rests and all 90,002 note entries.
The optional `--mirror` check verifies SHA-256 first, then uses only
`pickletools.genops` to recognize split names, piece/frame boundaries and
integer bytes. It never unpickles, imports a referenced class, executes
GLOBAL/REDUCE, or runs the Pyro loader. No data or weights are redistributed.

- JSON SHA-256: `2db9329f1881a1d3f49703ec556bf1d6f84b4f6c1d702c156536e93cf31e1c91`
- Pyro SHA-256: `69dc4c3e52800959ac0ab3b82aa3e5f55285ce64f1705acb3e3a8ef77a5c051c`

From the repository root with its editable package and test environment
installed. The measured library was `v0.1.0-alpha` / `0.1.0a0` at
`8b324a2eb1993bca0035a32e5ec394b024f29221`, CPython 3.12.14,
PyTorch 2.11.0+cpu. The benchmark is separate from the release. Use
an external scratch directory; the CLI refuses to overwrite results.

```sh
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
d=$(mktemp -d "${TMPDIR:-/tmp}/jsb.XXXXXXXX")
curl -fsSL https://raw.githubusercontent.com/czhuang/JSB-Chorales-dataset/9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d/jsb-chorales-quarter.json -o "$d/quarter.json"
curl -fsSL https://raw.githubusercontent.com/pyro-ppl/datasets/40fb5134e7febf7c9ba82efd9df5b9b4503e9397/polyphonic/jsb_chorales.pickle -o "$d/pinned.pickle"
.venv/bin/python -m pytest -q validation/music
.venv/bin/ruff check validation/music
.venv/bin/ruff format --check validation/music
.venv/bin/python validation/music/run.py "$d/quarter.json" --mirror "$d/pinned.pickle" --pilot --output "$d/pilot.json"
.venv/bin/python validation/music/run.py "$d/quarter.json" --mirror "$d/pinned.pickle" --output "$d/results.json"
```

The `--pilot` option exercises every model on all training pieces for
shortened schedules, evaluating **only** the first 20 training pieces.
Use `--seed 11` (or `23`, `37`) instead of `--pilot` to repeat one full
paired seed. Omit the second download and both `--mirror` options if
only the pinned JSON is available. Tests are offline. Timings vary;
bitwise agreement across different libraries and CPUs is not implied.

## What the library does here

- `RBM.fit` trains on shuffled frames (batch 192, Adam 0.02), starting
  with training note log odds. All temporal arms inherit the same trained
  weights and biases within seed, including copying the hidden bias into
  `b_init`. The seed is reset before each temporal construction and again
  before fine-tuning, pairing shuffled batches and CD streams. Dimensions
  of newly initialized recurrent parameters differ.
- `RTRBM` has hidden feedback only by default. `visible_feedback=True`
  adds the visible-bias path of Eqs. 8–10. `RNNRBM` instead has a separate
  tanh recurrent state projecting to both biases, not the paper's sigmoid
  Eq. 11. At the first frame the release uses a separate learned hidden
  bias and the base visible bias, not a learned initial recurrent vector.[1]
- For `RNNRBM` only, pretrain the recurrent visible logits with Eq. 12
  binary cross-entropy, Adam 0.005, starting from training log odds. Add
  the learned offset relative to those odds to the static visible bias.
  This is an adaptation, not Hessian-free pretraining.[1] `LSTMRTRBM` is a
  later comparator: hidden feedback plus a parallel LSTM-to-hidden path,
  not a second visible bias. Lyu et al. used 88 hidden and 88 LSTM units,
  momentum and a CD-10 to CD-25 schedule, unlike this common budget.[9]
- For variable lengths, `temporal_loss` uses the alpha's `_run` trace and
  `units.chain` / `units.score`. It masks out right padding before computing
  the CD contrast or drawing particles. Training uses float32, full BPTT,
  16 shuffled songs per batch including the last partial batch, real-frame
  mean loss, Adam 0.004 for spatial parameters and initial hidden bias,
  0.008 for temporal parameters, gradient norm clip 5. There is no final
  train+validation refit. Training CD is **not** the reported LL.
- Controls: copy the preceding frame (not the paper's learned Gaussian);
  or independent notes using training frequencies, either pooled or
  conditional on the previous same note being off/on. Use 0.5 pseudo-count
  per outcome and a separate first-frame estimate for the Markov model.
  Deterministic copy assigns zero mass to changes, hence LL is −∞ (`null`).

## Scoring and checks

Use observed prefixes within each piece. Only biases from before frame *t*
enter the forecast. Let `a,b` be its visible and hidden biases, `W` the
hidden-by-visible matrix, `sp` softplus, `v` the observed frame. Enumerate
all 1,024 binary hidden states `h` in float64 (chunks of 32 frames):

```text
s(h) = b·h + sum sp(a + h W)
log P(v | past) = a·v + sum sp(b + W v) - logsumexp_h s(h)
p = P(each note on | past) = sum_h softmax(s)_h sigmoid(a + h W)
```

This sums out **all** 88 visible bits analytically, rather than using the
paper's 100-run AIS estimate[1] or asking the alpha's Bernoulli `log_prob`
to enumerate 88 visible dimensions. Tests compare against the latter on
small systems for all five models, including a change to the current and
future observations; they check masked CD gradients against public `loss`
on equal lengths, masking on unequal lengths, reproducibility, selection,
aggregation, and sampling on a known distribution.

The paper names Bay-style frame accuracy but does not fully specify how
expectation and aggregation interact.[1] We use its lead author's summed
count definition[6] and give every song equal weight after length-normalizing
LL, consistent with the song-length convention described by Fagan & Iyengar.[7]
`ll` is mean per-song mean log probability, not per-note cross-entropy.
`acc_pct` is the mean over songs of `100 sum(v*p) / sum(v + (1-v)*p)`,
summing over notes and frames. This is a **ratio of expected counts**,
not bit agreement or thresholded classification. `ll_pooled` and
`acc_pooled_pct` pool frames or counts before division.

To also measure **expectation of the ratio**, independently draw 128
predictions per frame from its exact normalized law (draw `h` from the
weights above, then conditional Bernoulli notes; isolated seed 41023).
`mc_song_pct` averages the per-song intersection/union ratio over trials;
`mc_se_pp` is its Monte Carlo standard error in percentage points with
fitted models and songs fixed. `mc_frame_pct` instead averages individual
frame ratios over all frames and draws, counting an empty union as zero.
No sampling enters the primary LL or ACC. These alternative definitions
are diagnostics, not opportunities to choose the closest paper score.


## Sources

[1] https://arxiv.org/abs/1206.6392v1 — Boulanger-Lewandowski, Bengio & Vincent, ICML 2012 (sections 3–6, table 1)
[2] https://raw.githubusercontent.com/pyro-ppl/pyro/dev/pyro/contrib/examples/polyphonic_data_loader.py — Pyro polyphonic loader (source attribution and encoding)
[3] https://github.com/czhuang/JSB-Chorales-dataset — JSB-Chorales-dataset (quarter-note JSON)
[4] https://raw.githubusercontent.com/pyro-ppl/datasets/master/polyphonic/jsb_chorales.pickle — Pyro dataset mirror
[5] https://raw.githubusercontent.com/czhuang/JSB-Chorales-dataset/9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d/jsb-chorales-quarter.json — Pinned quarter-note JSON
[6] https://umontreal.scholaris.ca/server/api/core/bitstreams/d1fcfaac-888d-41e4-a6f6-ef9d32418254/content — Boulanger-Lewandowski, Modeling High-Dimensional Audio Sequences with Recurrent Neural Networks (Eq. 1.4)
[7] https://arxiv.org/abs/1808.02433v1 — Fagan & Iyengar, Robust Implicit Backpropagation, appendix D.2
[8] https://raw.githubusercontent.com/pyro-ppl/datasets/40fb5134e7febf7c9ba82efd9df5b9b4503e9397/polyphonic/jsb_chorales.pickle — Pyro pinned JSB mirror (passive cross-check only)
[9] https://ml.cs.tsinghua.edu.cn/~jun/pub/lstm-music.pdf — Lyu, Wu & Zhu, Polyphonic Music Modelling with LSTM-RTRBM (table 1)
