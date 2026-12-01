# Prediction-gradient magnitude and alignment on Pythia 1B

At training step 72,000, the analysis differentiates all 2,048 next-token losses in one full *season than* window and in the first window of each of ten original Pile batches. Each prediction retains its preceding context.

## Within-window decomposition

For prediction gradients $g_1,\ldots,g_T$, define the alignment ratio $\rho$ by

$$
\rho=\frac{\|\sum_i g_i\|_2}{\sum_i\|g_i\|_2},
\qquad
\left\|\frac1T\sum_i g_i\right\|_2
=\rho\,\frac1T\sum_i\|g_i\|_2 .
$$

| Measurement | Repeated window | Median of ten control windows |
|---|---:|---:|
| Mean individual gradient norm | 4,358 | 107.2 |
| Alignment ratio | 0.99772 | 0.03090 |
| Mean next-token loss (nats) | 0.963 | 2.202 |

The two factors multiply for each paired comparison. Relative to the first control, the individual norm ratio is 49.35 and the alignment ratio is 27.14, giving a reconstructed **1,339× window gradient ratio**. [Factors for all ten controls](results/factors.json)

![Gradient magnitude and direction by prediction position](results/prediction-gradients.png)

The last 1,024 positions account for 93.1% of the signed contribution along the window gradient. The final end-of-sequence prediction contributes 0.015% despite a loss of 6.54 nats. The cosine between the summed gradients for *season* targets and *than* targets is 0.994.

![Magnitude and alignment factors for each control](results/gradient-factors.png)

## Full-batch decomposition

Across ten batches the mean **full-batch** gradient norm ratio at 1% replacement is **223.1×**. Write the modified batch gradient as $R+P$, where $R$ sums the retained windows' contributions and $P$ sums the modified windows' contributions, including the partially replaced window. In all ten batches, $\|P\|_2^2/\|R+P\|_2^2$ exceeds 0.9999.

For the original window gradients $w_j$, the ratio $\|\sum_j w_j\|_2^2/\sum_j\|w_j\|_2^2$ ranges from 3.63 to 4.00. The denominator is the expected squared norm after independently flipping each gradient's sign with probability one half. Values above one indicate net reinforcement across windows.

## Reproduce the measurements

From the repository root, in the environment described in the main README:

```bash
python download.py --models 1b
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  examples/prediction_gradients/analyze.py --model 1b \
  --output runs/prediction-gradient-alignment/full
python examples/prediction_gradients/report.py \
  --run runs/prediction-gradient-alignment/full
```

The full-batch comparison includes the ten identical replacement windows, the partially changed eleventh window and the end-of-sequence boundaries used in the original search. The four-GPU run took about 17½ minutes on A100 80 GB cards.

Backward passes use BF16 with FP32 accumulation and FP64 scalar products. A numerical check compares the average of the individual gradients with a direct backward pass on the mean loss. The largest relative discrepancy across the eleven windows was 0.935%.

[Per-position measurements](results/payload.csv) include the target, loss, gradient norm, cosine with the window gradient and signed contribution. The [full summary](results/summary.json) records the window statistics, target groups and batch decompositions. The report command produces the detailed tables and plots for a new run.
