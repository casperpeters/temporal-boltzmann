# Fixed design before held-out scoring

Use the two complete UCI writer-independent splits, not random splits. Pilot on `.tra`
only (one seed, shortened epochs); allow budget adjustments before the full run. No
model selection or stopping using `.tes`. Separate datasets, fits and random streams;
no digit labels or writer information as features. CPU, float32 except for the linear
solve and nearest-neighbour distances; report all paired seeds (17, 29, 43), mean and
sample SD, including negative results. No paper-replication claim.

## PenDigits

* Input: eight ordered arc-length samples, coordinates /100, and first differences
  mapped to [0,1] (initial difference 0). One digit per sample. Primary: fraction
  correct on final prediction. Also macro recall over ten digits. Never pass a
  label into a recurrent state, **including during training**. No online claim.
* Cross-entropy on the last logit only for RTDRBM, SCRBM, and both gated SCRBMs;
  use the whole trajectory for joint ARTRBM (bias-free attention, Gaussian-visible
  RTRBM). Same affine input scaling 4(x−0.5), 48 hidden, Adam 0.006, clip 5,
  batch 128, 24 epochs. Same shuffle stream per seed regardless of constructor.
* Train RTDBN, AdaptiveRTDBN and DenoisingRTDBN [32,16] on bounded inputs
  (fractional Bernoulli CD-1, Adam 0.003, batch 128, six epochs per layer).
  Adaptive: one additional top epoch via adapt at 0.001, prune below 0.1 activity,
  split the largest positive drift; no depth change. Denoising: 12 full-batch
  fine-tuning epochs, 20% random masking at 0.003. Include random RTDBN and
  random / pre-adaptation AdaptiveRTDBN controls. Freeze before label use.
* Readout: same ridge probe on flattened top posterior sequence and on input
  features. Center, divide by training population SD (floor 1e-6) and sqrt(width);
  minimize mean summed squared one-hot error + 0.001 times squared weight norm,
  free intercept. Also include Euclidean 1-NN on original coordinates.

## OptDigits: component only

* Target: high-ink block (count ≥8 out of 16). Add iid N(0,0.30²) noise to
  normalized clean intensities, not to labels. Three independent noisy views
  per static image, distinct train/test noise. Logits [0, 4(noisy − 0.5)].
* Raw current logits, cumulative average of logits, learned patch bias, RTDFHead
  (2×2 patches, 32 hidden, three iterations, no affinity). Train learned models
  with cross-entropy over every pixel/view, Adam 0.01, clip 5, batch 128, 12 epochs.
  Evaluate first and third views (no future access). Primary: aggregate foreground
  IoU. Also pixel accuracy and mean cross-entropy (nats). This is denoising with
  derived targets, not video or human-annotated semantic segmentation.
