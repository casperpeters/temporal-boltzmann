# Zebrafish: temporal prediction on small panels

![One-step and four-horizon scores](prediction.png)

**The strongest evidence here is for a continuous state with persistence.** The full dReLU RTRBM outperformed the full binary RTRBM on one-step conditional NLL, but the diagonal dReLU control beat the full dReLU model in every matched seed × test segment comparison (18/18). These are repeated measurements on two recordings, **not** 18 independent biological replicates. The result does not establish a need for learned cross-unit recurrent links. A diagonal U still permits spatial mixing through W.

## Primary test scores

Means ± sample SD across three optimization seeds; deterministic controls have one value. Lower is better. NLL is nats per joint six-bit frame; Brier is per neuron. Scores exclude each window’s first frame. See [protocol](PROTOCOL.md), [preparation](README.md) and [individual records](../results/panel.json).

| Configuration | Fish 4 NLL | Fish 4 Brier | Fish 7 NLL | Fish 7 Brier |
| --- | ---: | ---: | ---: | ---: |
| `TRBM` | 3.3393 ± 0.0059 | 0.1917 ± 0.0003 | 2.7753 ± 0.0645 | 0.1582 ± 0.0037 |
| `binary` | 3.3413 ± 0.0110 | 0.1924 ± 0.0007 | 2.7815 ± 0.0226 | 0.1593 ± 0.0020 |
| `causal_attention` | 3.2775 ± 0.0989 | 0.1875 ± 0.0073 | 2.7632 ± 0.0093 | 0.1588 ± 0.0009 |
| `diagonal` | 3.1255 ± 0.0546 | 0.1755 ± 0.0041 | 2.7117 ± 0.1032 | 0.1538 ± 0.0073 |
| `diagonal_drelu` | 2.5481 ± 0.0170 | 0.1362 ± 0.0009 | 2.2545 ± 0.0189 | 0.1233 ± 0.0013 |
| `fixed_graph` | 3.3449 ± 0.0104 | 0.1915 ± 0.0009 | 2.7705 ± 0.1686 | 0.1574 ± 0.0137 |
| `iid` | 3.8473 | 0.2245 | 4.0465 | 0.2407 |
| `joint_pretrained` | 2.7090 ± 0.0538 | 0.1474 ± 0.0038 | 2.3412 ± 0.0036 | 0.1295 ± 0.0002 |
| `learned_graph` | 3.3399 ± 0.0110 | 0.1923 ± 0.0009 | 2.8230 ± 0.0575 | 0.1623 ± 0.0045 |
| `markov` | 2.9419 | 0.1572 | 2.8549 | 0.1502 |
| `multilag` | 3.3262 ± 0.0253 | 0.1910 ± 0.0021 | 2.7361 ± 0.0077 | 0.1570 ± 0.0009 |
| `multimodal` | 3.3413 ± 0.0110 | 0.1924 ± 0.0007 | 2.7815 ± 0.0226 | 0.1593 ± 0.0020 |
| `observed` | 2.7658 ± 0.0070 | 0.1488 ± 0.0004 | 2.3609 ± 0.0057 | 0.1310 ± 0.0010 |
| `recurrent_drelu` | 2.8568 ± 0.0077 | 0.1583 ± 0.0006 | 2.4071 ± 0.1000 | 0.1325 ± 0.0061 |
| `reservoir` | 3.2365 ± 0.1393 | 0.1863 ± 0.0115 | 2.7738 ± 0.1288 | 0.1705 ± 0.0181 |
| `static` | 3.7399 ± 0.0157 | 0.2244 ± 0.0001 | 3.2780 ± 0.0134 | 0.2409 ± 0.0012 |
| `static_drelu` | 3.6062 ± 0.0033 | 0.2255 ± 0.0004 | 3.2223 ± 0.0410 | 0.2475 ± 0.0133 |
| `transfer_frozen` | 3.6334 ± 0.1634 | 0.2127 ± 0.0134 | 3.2686 ± 0.0647 | 0.1845 ± 0.0049 |
| `transfer_slow` | 3.6278 ± 0.1628 | 0.2122 ± 0.0132 | 3.2411 ± 0.0674 | 0.1826 ± 0.0050 |

`binary` uses full hidden-only recurrence. `observed` is CRBM and `reservoir` is EchoStateCRBM. `multimodal` uses a partition of the same visible matrix; its joint scores equal `binary` by construction with the same seed. The two transfer arms use a **newly trained** static dReLU mapping, not historical cRBM weights; `joint_pretrained` retains the continuous law. That comparison changes multiple training choices.

## Hidden-law ablation and four-step forecast (post hoc)

The diagonal Gaussian control slightly beats learned dReLU on Fish 4 but loses to it on Fish 7. With full recurrence, the fixed Gaussian beats learned dReLU on mean one-step NLL in both. The evidence does not isolate a consistent benefit of fitting two separate half-potentials. Tests reuse the same data and are exploratory; there was no new model selection. Forecasts use a six-frame prefix and do not ingest the true suffix. Brier columns below are means; plus-one is from a fixed prefix, not every possible prefix. [Per-seed horizon results](../results/ablation.json).

| Fish | Hidden model | Rolling NLL | Brier +1 | +2 | +3 | +4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `diagonal_bernoulli` | 3.1255 ± 0.0546 | 0.1821 | 0.1819 | 0.1878 | 0.1968 |
| 4 | `diagonal_drelu` | 2.5481 ± 0.0170 | 0.1452 | 0.1453 | 0.1469 | 0.1582 |
| 4 | `diagonal_gaussian` | 2.5402 ± 0.0018 | 0.1437 | 0.1432 | 0.1439 | 0.1563 |
| 4 | `linear_bernoulli` | 3.3413 ± 0.0110 | 0.1990 | 0.1923 | 0.1983 | 0.2020 |
| 4 | `linear_drelu` | 2.8568 ± 0.0077 | 0.1694 | 0.1607 | 0.1632 | 0.1733 |
| 4 | `linear_gaussian` | 2.7913 ± 0.0861 | 0.1616 | 0.1581 | 0.1563 | 0.1690 |
| 4 | `markov` | see above | 0.1671 | 0.1752 | 0.1886 | 0.2063 |
| 7 | `diagonal_bernoulli` | 2.7117 ± 0.1032 | 0.1575 | 0.1692 | 0.1674 | 0.1762 |
| 7 | `diagonal_drelu` | 2.2545 ± 0.0189 | 0.1286 | 0.1421 | 0.1437 | 0.1561 |
| 7 | `diagonal_gaussian` | 2.3078 ± 0.0361 | 0.1309 | 0.1440 | 0.1442 | 0.1567 |
| 7 | `linear_bernoulli` | 2.7815 ± 0.0226 | 0.1626 | 0.1720 | 0.1690 | 0.1757 |
| 7 | `linear_drelu` | 2.4071 ± 0.1000 | 0.1353 | 0.1481 | 0.1509 | 0.1644 |
| 7 | `linear_gaussian` | 2.3618 ± 0.0097 | 0.1317 | 0.1424 | 0.1477 | 0.1604 |
| 7 | `markov` | see above | 0.1608 | 0.1734 | 0.1885 | 0.2057 |

## Component probes

With known fish ID on pooled, rank-aligned panels, test NLL was 3.0078 ± 0.0389 (`binary`), 2.9124 ± 0.1521 (`subject_binary`), 2.7436 ± 0.0921 (`subject_categorical`). These are within-subject predictions, not evidence for unseen animals.

Fish 4 missing-stream Brier: 0.1986 ± 0.0012 versus 0.2226 for the training means. Fish 7 missing-stream Brier: 0.1654 ± 0.0026 versus 0.2365 for the training means. The second stream is withheld completely. The first is clamped, including at the frame being scored. This is imputation, not forecasting.

Regenerate the figure with `MPLBACKEND=Agg python -m validation.fish.plot validation/results prediction.png`.
