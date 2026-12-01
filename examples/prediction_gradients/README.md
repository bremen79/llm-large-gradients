# Where the “season than” gradient comes from

On Pythia 1B, filling 1% of a batch with *season than* made the batch gradient 223 times as large. Why? Were the individual predictions producing larger gradients, were those gradients pointing in the same direction, or both?

I measured the gradient of each of the 2,048 predictions in one full window of the repeated text. For comparison I took the first window from each of the ten original batches. The mean prediction-gradient norm was **41 times as large** as the median of the ten control means. And averaging preserved **99.8%** of the mean gradient length in the repeated window, compared with **3.1%** in the median control. The two effects multiply when comparing one window with another. The 223× figure compares two *whole batches*, including the text they share.

![Gradient magnitude and direction by prediction position](results/prediction-gradients.png)

Read the plot from left to right as the repeated context grows. The last half of the window accounts for about **93%** of the signed contribution along the window gradient. Was one difficult prediction at the end responsible? The final end-of-sequence target had a loss of 6.54 nats but contributed only **0.015%** on that measure. The gradients for the two alternating words also agreed: summing separately over positions predicting *season* and *than* gave two vectors with cosine **0.994**.

![Comparison of prediction magnitudes and alignment with each clean window](results/gradient-factors.png)

## How the numbers fit together

Let ρ be the length of the sum of the prediction gradients divided by the sum of their lengths. Then the norm of the window’s mean gradient is exactly ρ times the mean individual norm. For the first control window, for example, the two factors are 49.35 and 27.14: together they give a **1,339×** window ratio. The [per-control factors](results/factors.json) give the comparison for all ten windows.

A small ρ is quite ordinary when averaging vectors that point in unrelated directions. To see whether the *original batches* showed unusual opposition, I compared the squared length of each batch’s sum with what I would expect if I independently flipped the signs of its 1,024 window gradients. The observed squared length was **3.63–4.00 times** that expectation. The original windows reinforced one another on balance. In the modified batches, the repeated windows dominated the sum. Their cross-term with the retained text was small in every batch.

This explains how the gradients combine for this pattern at this checkpoint. Why the individual predictions develop such large gradients as the context grows is still open.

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

I used Pythia 1B at step 72,000 and the original Pile batches. Each prediction sees its full preceding context. The full-batch comparison includes the ten identical replacement windows, the partially changed eleventh window and the end-of-sequence boundaries used in the original search. The four-GPU run took about 17½ minutes on A100 80 GB cards.

Backward passes use BF16 with FP32 accumulation and FP64 scalar products. As a numerical check I compared the sum of the individual prediction gradients with a direct backward pass on the mean loss. The largest relative discrepancy across the eleven windows was 0.935%.

[Per-position measurements](results/payload.csv) include the target, loss, gradient norm, cosine with the window gradient and signed contribution. The [full summary](results/summary.json) records the window statistics, target groups and batch decompositions. The report command produces the detailed tables and plots for a new run.
