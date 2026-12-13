# Historical implementation and device checks

Use the [recording preparation instructions](../fish/README.md) to create `$work/data` and `$work/out`. Keep the old implementation in a **fresh, trusted git archive**. Loading source executes Python, so the script verifies both module hashes and checks for empty initializers before importing. Do not substitute a dirty clone, cached Python package or third-party artifact.

```bash
ref=de1dec66151af5440d79141fb9d122367ed1a3bd
git clone https://github.com/benglitz/Zebrafish_RTRBM.git "$work/upstream"
mkdir "$work/pinned"
git -C "$work/upstream" archive "$ref" zebrafish_rtrbm | tar xf - -C "$work/pinned"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -m validation.parity.historical "$work/pinned" "$work/data" "$work/out/historical.json"
# In a CUDA-enabled environment with the same project installed and tqdm available:
python -B -m validation.parity.devices "$work/out/devices.json"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -m validation.parity.drift "$work/pinned" "$work/data" "$work/out/drift.json" --cuda
python -m validation.check "$work/out"
```

Without a CUDA device, omit `devices` and run `drift` without `--cuda`; the complete verification command requires actual CUDA results. The historical comparison used host float32, PyTorch 2.11.0+cpu; `drift` and `devices` ran on PyTorch 2.11.0+cu128 with an RTX 5080, not a simulator. No half precision or TF32 matmuls. Device results record the largest absolute differences and check each element with the stored absolute plus relative tolerance. Reduction order can vary between runs. This is not a performance benchmark.

## Results and limitations

### The estimator matters

For [ten paired synthetic updates](../results/historical.json), the largest absolute differences were 1.19e−7 in filtering, 1.19e−7 in replayed conditional probabilities, 1.97e−6 in the matched gradient and 5.96e−8 after the matched SGD step. In contrast, the largest parameter discrepancy in the **unmodified** final-state gradient ranged from 0.619 to 1.786 across trials. Use the adapter for a differential check, not as evidence that the two trainers are interchangeable.

### Full-dimensional filters on archived weights

Maximum absolute hidden-mean differences on the same three observed test segments ([raw diagnostics](../results/drift.json)). Each segment starts from the initial bias. No learning or sampling is involved.

| Comparison | Fish 4: 500 frames × 3 | Fish 7: 750 frames × 3 |
|---|---:|---:|
| Original vs alpha, FP32, same supplied history | 3.21e−5 | 7.81e−6 |
| Original vs alpha, FP32, separate histories | 3.21e−5 | **0.9412** |
| Original vs alpha, FP64, separate histories | 1.59e−14 | 4.67e−9 |
| Alpha CPU vs CUDA, FP32, separate histories | 1.25e−5 | **0.9913** |
| Alpha CPU vs CUDA, FP64, separate histories | 1.64e−14 | 1.65e−9 |

Fish 7's mean FP32 error between implementations was only 0.000589, but 1,548 of 225,000 entries differed by more than 0.01, starting at frame 394 (one-based). Regrouping only the additions in the alpha recurrence produced a maximum difference of 0.989 relative to the original alpha arithmetic. Comparing each implementation with **its own** FP64 run also gave differences above 0.99. This is consistent with small rounding differences amplified through the recurrent history. It is not evidence that CUDA alone or one particular implementation is at fault.

**Post hoc reset check.** Repeat the FP32 comparison on the same inputs and batch, including each final partial block, restarting both filters at fixed intervals. At the sequence lengths stored in the checkpoints (35 frames for Fish 4 and 15 for Fish 7), maximum discrepancies were 3.21e−5 and 3.33e−5. For Fish 7, resets every 100 frames gave 0.0604 (8 entries above 0.01); every 250 frames gave 0.9412 (1,149 entries above 0.01). These are not safe universal cutoffs. Resets **change the conditioning context**. Use FP64 as a reference and check the intended sequence length, batch layout and checkpoint instead of silently shortening the task.

### Short device checks

All [72 comparisons](../results/devices.json) passed elementwise tolerance on the tested GPU. The maxima below aggregate 36 cases per precision. A second run also passed all 72; one recorded FP64 loss discrepancy changed by 2.22e−16. Expect tolerance agreement, not byte-identical JSON.

| Dtype | Absolute / relative tolerance | Output | Loss | Gradient | Updated parameter |
|---|---|---:|---:|---:|---:|
| FP32 | 1e−5 / 1e−4 | 4.77e−7 | 1.91e−6 | 4.77e−7 | 7.45e−9 |
| FP64 | 1e−10 / 1e−9 | 1.33e−15 | 3.55e−15 | 5.13e−16 | 1.39e−17 |

## What the archive comparison means

- Five seeds, 7 sequences of length 12, 9 binary visibles and 5 hidden units. Copy every parameter, including distinct biases. Compare filtering and conditional Gibbs probabilities. Record reference Bernoulli draws, transpose them into the library layout and replay them while checking the corresponding probabilities. Do not assume that equal seeds imply aligned samples.
- The archive counts the initial data as state zero. Match `CDk=2,15` to 1 and 14 transitions. In `matched_gradient` differentiate a fixed-draw contrast that sums over time and averages over the batch. Average all negative states, including state zero. Keep the indirect gradient through the negative hidden biases but replace the direct negative W derivative with the paired sampled hidden–visible products. This is an adapter for comparing estimators, **not** the alpha's training rule or the gradient of an exact likelihood.
- Compare all five gradients and one plain SGD update at 0.01 (no momentum, regularization or scale adjustment). The separate `unmodified_final_state_gradient` uses the alpha's unaltered final-state estimator, rescaled for sign and sequence length. It is expected to differ. The alpha uses Adam by default; neither optimizer trajectories nor the published paper's training schedule were reproduced.
- `drift` compares frozen historical parameters on three contiguous observed segments per fish with no resets inside a segment. `free_history` means each implementation recursively updates its **own** mean while reading the same observations; it is **not** free generation. `same_history` injects the archive's previous mean into every library step. `grouping_vs_alpha` changes only the grouping of the two projections and the bias, preserving matrix layout. `double` compares implementations in FP64: all parameters and inputs are converted, and the archive's default recurrent-buffer dtype is set to FP64. No weights are refit. `over_01` counts absolute differences **above 0.01**.
- The 36 short device cases cover the executable public configuration matrix plus the input-gated classifier, dReLU law and field head. Shared weights, inputs and labels, CPU versus CUDA, FP32 and FP64. Compare outputs, exact generative loss (or classification loss, reconstruction MSE for deep stacks and mean log partition for the standalone law), gradients and one SGD step. These checks do not imply matching stochastic chains or long training runs. An architecture with good short-case agreement can still be sensitive on trained weights and long sequences.
