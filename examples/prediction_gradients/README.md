# Where the “season than” gradient comes from

This analysis uses the published Pythia 1B step-72,000 checkpoint and its original
Pile evaluation batches. Weights stay fixed. No optimizer updates, checkpoints or
full gradient files are produced.

From the repository root, in the environment described in the main README:

```bash
python download.py --models 1b
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  examples/prediction_gradients/analyze.py --model 1b \
  --output runs/prediction-gradient-alignment/full
python examples/prediction_gradients/report.py \
  --run runs/prediction-gradient-alignment/full
```

The payload is reconstructed from the published token IDs, not retokenized text.
Its ten full windows at 1% are identical. The partial eleventh window, original
context and EOS boundaries follow the published sensitivity experiment exactly.

We differentiate every one of the 2,048 individual next-token losses in a full
payload window, keeping the same full forward context. We also analyze the first
window of each of the ten original evaluation batches, without selecting controls
by their gradient. GPUs split prediction positions; gradients are reduced to
scalars and discarded. CSVs record target IDs, losses, norms, cosine with the
window mean gradient, and signed contributions to its squared norm. The final EOS
prediction is included and separately identified in the payload target groups.

For component gradients `g_i`, we report:

- `rho = norm(sum g_i) / sum norm(g_i)`: 1 means no cancellation; 0 means complete
  cancellation. A small value can arise from averaging unrelated directions.
- `squared_norm_vs_random_signs = norm(sum g_i)^2 / sum norm(g_i)^2`: compares the
  actual sum with the expected squared norm after independently flipping signs.
  Values above 1 mean net reinforcement; below 1 mean net opposition.
- `norm_weighted_pairwise_cosine`: the mean cosine between distinct components,
  weighted by the product of their norms. This is derived from the exact sum and
  component norms, without constructing the full pairwise matrix.

The same statistics are measured across **all 1,024 windows** of each original
batch. The injected gradient is decomposed into retained windows `R` and payload
windows `P`, including the partial window: `norm(R+P)^2 = norm(R)^2 + norm(P)^2 +
2 dot(R,P)`. Batch hashes and RMS ratios are compared with the published results.
This measures cancellation between windows in the full batches; token-level
measurements cover the eleven selected windows, not every token in every batch.

Weights and backward computations use the original BF16 arithmetic, with FP32
gradient accumulation and FP64 scalar products. Each window reports how closely
the summed individual gradients reconstruct a direct mean-loss backward pass.
Rounding means these need not match exactly. Model fingerprints are checked
before and after the analysis. Outputs can resume completed windows and batches
under the same configuration. `--positions N` is a shorter diagnostic using only
the first N losses while preserving the full input window.

## Recorded results

The complete run measured **22,528 individual prediction gradients** and
**10,240 original-batch window gradients** on four A100 80 GB GPUs in
**17 minutes 26 seconds**. Model fingerprints were unchanged;
no optimizer updates, checkpoints or gradient-vector files were produced.

Both proposed effects are present: the payload's mean individual gradient norm
is **40.66×** the median control value, and its alignment ratio is
**32.28×** the median control value. The payload has rho **0.99772**,
compared with a clean-window median of **0.03090**. Large individual gradients
therefore reinforce, while the clean windows largely average unrelated directions.
The result is not explained by one exceptional prediction: the largest 1% of
prediction norms account for only 8.74% of the sum of squared norms. The final
EOS prediction contributes only 0.0154% of the window's squared norm under the
signed attribution.

Across the ten complete batches, the mean 1% RMS ratio is **223.1018×**,
reproducing the published result. Between windows, the original batches have
squared norms **3.635–3.996×** the random-sign expectation, indicating net
reinforcement rather than net opposition. The payload dominates the injected
batch norm; its cross-term with retained data is small.

These measurements establish how individual prediction gradients combine.
They do not isolate why the model produces unusually large individual gradients
on this repeated text. The token-level control measurements cover ten windows;
the complete-batch statistics below measure cancellation between window gradients.

| Quantity | Payload | Median clean window |
|---|---:|---:|
| Mean next-token loss (nats) | 0.96316365 | 2.2021452 |
| Direct window gradient RMS | 0.13672506 | 0.00010232947 |
| Mean individual prediction RMS | 0.1370057 | 0.0033692729 |
| Median individual prediction RMS | 0.024857824 | 0.0031665526 |
| Mean individual prediction-gradient norm | 4357.9478 | 107.17157 |
| rho | 0.99772114 | 0.030903645 |
| Squared norm / random-sign expectation | 609.1969 | 1.1261469 |
| Norm-weighted mean pairwise cosine | 0.99544002 | 0.00010701283 |
| Top 1% share of sum of squared prediction norms | 0.087381624 | 0.11487863 |
| Relative reconstruction error | 0.0046447746 | 0.0086851478 |

The reconstructed window ratio is exactly the product of the mean individual
gradient-norm ratio and the rho ratio. These factors are recorded per control below.

| Control | Individual norm ratio | rho ratio | Window ratio |
|---|---:|---:|---:|
| clean-01 | 49.3522 | 27.1376 | 1339.3 |
| clean-02 | 101.697 | 29.2435 | 2973.98 |
| clean-03 | 38.0236 | 35.0405 | 1332.37 |
| clean-04 | 39.3052 | 33.4002 | 1312.8 |
| clean-05 | 39.6636 | 34.06 | 1350.94 |
| clean-06 | 66.0924 | 25.3875 | 1677.92 |
| clean-07 | 40.3367 | 32.9539 | 1329.25 |
| clean-08 | 40.9952 | 31.6425 | 1297.19 |
| clean-09 | 35.7772 | 35.0278 | 1253.19 |
| clean-10 | 69.3373 | 25.1833 | 1746.14 |

Largest relative reconstruction error across windows: **0.935%**.
This is the measured mismatch between separately accumulated BF16 prediction
gradients and one direct combined backward pass, not a statistical confidence interval.

### Target groups and EOS

**1134 of 2048** prediction gradients have cosine above 0.99 with the window gradient.
Their signed squared-window-norm contributions sum to **0.961355**.
Cosine between the sums for season and than targets: **0.994133**.
The final EOS prediction has loss **6.53668**, gradient RMS **0.0437225**
and signed squared-window-norm contribution **0.000154142**.
Signed contributions can be negative or exceed one; they describe projections
onto the total gradient, not isolated causal fractions.

![Per-prediction measurements](results/prediction-gradients.png)

![Magnitude and alignment factors](results/gradient-factors.png)

### Original full batches

These cancellation statistics treat the 1,024 window gradients as components;
they do not measure every individual token gradient in these batches.

| Batch | Clean rho | Squared norm / random signs | 1% RMS ratio | Retained/payload cosine |
|---|---:|---:|---:|---:|
| 1 | 0.0636084 | 3.99561 | 213.812 | 0.00171257 |
| 2 | 0.0625544 | 3.89863 | 221.257 | -0.000380913 |
| 3 | 0.0611457 | 3.7215 | 224.784 | 0.00264864 |
| 4 | 0.0608756 | 3.68809 | 223.836 | 0.00152784 |
| 5 | 0.0604499 | 3.65055 | 227.886 | -0.000161815 |
| 6 | 0.0609807 | 3.69077 | 223.687 | 0.000257701 |
| 7 | 0.0607784 | 3.67499 | 224.095 | 0.00600931 |
| 8 | 0.0625866 | 3.90359 | 219.564 | 0.00195177 |
| 9 | 0.0608969 | 3.6962 | 225.248 | 0.0011584 |
| 10 | 0.0604222 | 3.63457 | 226.848 | 0.00208559 |

Mean full-batch RMS ratio: **223.102**; range **213.812–227.886**.

### Squared-norm decomposition

Components are normalized by the injected batch's squared gradient norm.

| Batch | Retained norm squared | Payload norm squared | Cross term |
|---|---:|---:|---:|
| 1 | 2.1555854e-05 | 0.99996254 | 1.5902027e-05 |
| 2 | 2.019949e-05 | 0.99998323 | -3.4239142e-06 |
| 3 | 1.932835e-05 | 0.99995738 | 2.3288486e-05 |
| 4 | 1.9702467e-05 | 0.99996673 | 1.3563155e-05 |
| 5 | 1.868053e-05 | 0.99998272 | -1.3987442e-06 |
| 6 | 1.9661207e-05 | 0.99997805 | 2.2853209e-06 |
| 7 | 1.9551948e-05 | 0.99992731 | 5.314152e-05 |
| 8 | 2.0263436e-05 | 0.99996217 | 1.7571421e-05 |
| 9 | 1.951859e-05 | 0.99997025 | 1.0235416e-05 |
| 10 | 1.9136191e-05 | 0.99996262 | 1.8246475e-05 |

A small rho alone does not establish unusually strong cancellation: averaging
unrelated directions also makes rho small. The random-sign comparison distinguishes
net reinforcement (>1) from net opposition (<1).

The window ratios and full-batch ratios have different denominators. The former
compare one payload window against one clean window; the latter compare complete
injected and original batches, including all retained windows and the partial payload.

See [summary.json](results/summary.json) for EOS/target-group decomposition and full reconstruction checks.
