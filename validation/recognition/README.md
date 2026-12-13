# Writer-independent recognition and image refinement

These are application checks of the [public alpha](../../docs/coverage.md), **not
replications**. [Protocol](PROTOCOL.md) fixes the methods and metrics before test
scoring. [Results](results.json) includes individual seeds, timings, input
digests and adaptation diagnostics. Values below are percentages (mean ± sample
SD over seeds 17, 29 and 43). Variation is from initialization and training, plus
observation noise for images, **not** from drawing new splits or subjects.

## PenDigits: classify a complete pen trace

Use all 7,494 training trajectories from 30 writers and 3,498 test trajectories
from 14 other writers. UCI already normalized and resampled each trace at eight
arc-length positions, not uniform times.[1][3] We add backward differences.
Accuracy counts correct digit predictions per trace. Macro recall averages the ten
per-digit recalls equally.

| Method | Accuracy | Macro recall |
|---|---:|---:|
| 1-NN | 97.74 ± 0.00 | 97.76 ± 0.00 |
| input-ridge | 82.19 ± 0.00 | 82.31 ± 0.00 |
| RTDRBM | 96.38 ± 0.64 | 96.43 ± 0.66 |
| SCRBM | 96.09 ± 0.78 | 96.13 ± 0.78 |
| GatedSCRBM-input | 97.54 ± 0.15 | 97.58 ± 0.15 |
| GatedSCRBM-output | 97.51 ± 0.57 | 97.55 ± 0.55 |
| ARTRBM | 94.42 ± 0.18 | 94.46 ± 0.18 |
| random-RTDBN | 82.24 ± 0.13 | 82.36 ± 0.13 |
| RTDBN | 77.65 ± 0.30 | 77.73 ± 0.30 |
| random-AdaptiveRTDBN | 82.32 ± 0.18 | 82.42 ± 0.19 |
| pre-adapt-AdaptiveRTDBN | 80.03 ± 0.63 | 80.06 ± 0.66 |
| AdaptiveRTDBN | 80.13 ± 0.50 | 80.16 ± 0.53 |
| DenoisingRTDBN | 77.64 ± 0.12 | 77.69 ± 0.13 |

**1-NN on the ordered coordinates had the best mean accuracy.** The input and
output gates trailed by 0.20 and 0.23 percentage points; the output gate beat 1-NN
in two individual runs. The per-step classifiers here use just their last logits
with predicted feedback, never labels, even in training. This changes the task
from sequence tagging.[5][6] ARTRBM uses joint training on pen trajectories, not
a staged reproduction of the original attention experiment.[7]

The same train-standardized ridge probe reads either the input features or all
top-layer posterior means in time order, **after freezing** the encoder. All
trained stacks fell below both input ridge and their random-initialization
controls. AdaptiveRTDBN used the alpha's drift proxy, not the paper's complete
criterion.[8] Each seed split one unit (16 → 17), with no pruning or layer growth.
Its pre-adaptation control also lacks the extra top-layer training epoch, so the
small difference cannot be attributed to splitting. DenoisingRTDBN uses the
alpha's experimental masking routine. These probe results do not measure
likelihood, forecasting or performance with supervised fine-tuning.

## OptDigits: RTDFHead as a component

Use all 3,823 training and 1,797 test images (30 vs 13 different writers).
Each pixel in the 8×8 representation counts ink in a 4×4 block.[2][4] Predict
whether that count is at least eight, not the digit identity. Generate three
independent noisy views of each **static** image from intensities, not masks.
Only noisy unary scores enter the head. All methods see the same draws per seed;
no future view is used. Foreground IoU pools intersection and union over the
whole test set at a given view. Pixel accuracy uses both classes; the JSON also
reports mean pixel cross-entropy in nats.

| Method | First-view IoU | Third-view IoU | Third-view pixel accuracy |
|---|---:|---:|---:|
| raw | 68.26 ± 0.14 | 68.28 ± 0.22 | 87.79 ± 0.10 |
| running-mean | 68.26 ± 0.14 | 83.13 ± 0.12 | 94.19 ± 0.04 |
| patch-bias | 73.15 ± 0.07 | 72.97 ± 0.09 | 89.99 ± 0.06 |
| RTDFHead | 73.96 ± 0.02 | 74.54 ± 0.08 | 90.56 ± 0.03 |

RTDFHead improved first-view IoU by 5.69 points over raw logits but only 0.81
over a learned patch bias. At view three it gained 6.27 points over the current
noisy view and lost 8.59 to averaging the three logits. A simple average works
well when pixels are perfectly aligned. No video, human segmentation annotations,
backbone, optical flow or pairwise affinities were tested; this is not a
reproduction of the video system.[9]

## Data and reproduction

The two tasks never share examples or fitted parameters. Both use the complete
`.tra` and `.tes` tables as published; no validation split, exclusions, test-time
fitting, or original compressed streams. Writer separation comes from UCI's
partition documentation, not a reconstruction of IDs (absent in these tables).
The loader separately checks exact cross-split input duplicates, dimensions,
ranges, labels and ZIP SHA-256 before evaluation.[3][4]

* PenDigits, E. Alpaydin & F. Alimoglu, DOI `10.24432/C5MG6K`.[10] ZIP[3]:
  `1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64`
* OptDigits, E. Alpaydin & C. Kaynak, DOI `10.24432/C50P49`.[11] ZIP[4]:
  `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`

Run from the root with the alpha installed in `.venv` (`v0.1.0-alpha`,
`8b324a2eb1993bca0035a32e5ec394b024f29221`, package `0.1.0a0`). Tested with
Python 3.12.14, torch 2.11.0+cpu, pytest 9.2.0 and Ruff 0.17.7. No extra data
libraries. The cache and rerun output belong outside the checkout. Use a fresh
output filename for each run.

```sh
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cache="${TMPDIR:-$HOME/.cache}/tb2/recognition"
.venv/bin/python -m pytest -q validation/recognition
.venv/bin/ruff check validation/recognition
.venv/bin/ruff format --check validation/recognition
.venv/bin/python validation/recognition/run.py --cache "$cache" --pilot
.venv/bin/python validation/recognition/run.py --cache "$cache" --output "$cache/rerun.json"
```

The one-seed pilot used only training data and shortened epoch counts (2.11 s).
The full run used one CPU thread: 77.49 s wall, 77.13 s process CPU, excluding
imports and loading. Per-method wall times include training and scoring. Timings
are illustrative, not controlled throughput measurements.

## Sources

[1] https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits — UCI: Pen-Based Recognition of Handwritten Digits
[2] https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits — UCI: Optical Recognition of Handwritten Digits
[3] https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip — UCI pen archive
[4] https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip — UCI optical archive
[5] https://arxiv.org/abs/1710.02245v2 — Tran et al.: RTDRBM
[6] https://doi.org/10.1109/tnnls.2019.2958103 — Tran et al.: SCRBM with gated units
[7] https://pmc.ncbi.nlm.nih.gov/articles/PMC5982540 — Zhang et al.: ARTRBM
[8] https://arxiv.org/abs/1807.03953v1 — Ichimura & Kamada: adaptive RTDBN
[9] https://web.engr.oregonstate.edu/~sinisa/research/publications/eccv16_videoseg.pdf — Lei & Todorovic: RTDF
[10] https://archive.ics.uci.edu/api/dataset?id=81 — UCI metadata: PenDigits
[11] https://archive.ics.uci.edu/api/dataset?id=80 — UCI metadata: OptDigits
