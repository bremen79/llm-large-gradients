# The motivating DNA experiment

The original DNA-containing FineWeb batch produces a larger full-batch gradient
than a matched replacement batch, followed by a small validation-loss bump.
The [reproduction scripts](../examples/modded_nanogpt_dna/) train from scratch,
retain the branch state in RAM, and save no checkpoints.
Use `--survey` on both the downloader and trainer to include the frozen-corpus
distribution; per-update training RMS is recorded by default.

The model uses the historical modded-nanogpt Track-3 entry-6 architecture and
optimizers: Muon for transformer matrices and auxiliary AdamW for the other
parameters. The global batch contains 512 windows × 1,024 targets. Gradient RMS
is measured over all 162,354,816 parameters, before optimizer transformations,
for the mean token loss. Both branches retain the original learning-rate
schedule and optimizer history.

## DNA and replacement continuations

After 2,506 training updates, the DNA branch processes the original next batch.
The replacement branch substitutes global windows 219–244 with ordinary-text
windows 27–52 from that same batch, replacing both inputs and targets. These
26 windows are 5.078125% of the batch. This is a whole-window control, including
surrounding text, rather than an edit restricted to nucleotide characters.
Both branches then process the same nineteen following batches.

The recorded from-scratch run uses four A100 80 GB GPUs and takes **39 minutes
4 seconds**, including validation and both branches. No checkpoints are saved.

| Measurement | Value |
|---|---:|
| DNA full-batch gradient RMS | 1.58603 × 10⁻⁵ |
| Replacement full-batch gradient RMS | 5.66883 × 10⁻⁶ |
| DNA/replacement RMS ratio | **2.79782×** |
| Validation loss before DNA | 3.36864510 |
| Peak DNA validation loss, update 2,509 | 3.36944580 |
| Peak increase above pre-DNA loss | **0.00080070** |
| Maximum paired excess over replacement | 0.00063629 |
| First crossing below pre-DNA validation loss | Update 2,515: nine updates |

Losses are cross-entropy in nats/token. A first crossing does not establish
permanent recovery. The gradient effect is substantial, while the validation
bump is small; gradient magnitude alone does not determine training harm.

![DNA and replacement continuations](comparison.png)

[Every continuation measurement](measurements.csv), [summary](summary.json),
[run metadata](run.json) and [artifact provenance](provenance.json) are included.

[dna-sample.txt](dna-sample.txt) contains the exact original 26 input windows,
decoded with GPT-2's tokenizer. The excerpt contains 26,624 tokens and 54,954
characters. It is not the complete biological document. Token locations and
hashes are in [dna-sample.json](dna-sample.json); the reproducer downloads the
original token IDs and never retokenizes this text for training.

## Fixed-checkpoint reference distribution

These measurements use the **original eight-GPU seed-42 checkpoint at update
2,506**, held fixed while scanning all twenty local FineWeb training shards.
They are separate from the from-scratch four-GPU training trajectory. There were
no optimizer updates during this scan. Incomplete shard tails are omitted:
3,800 full batches contain 1,992,294,400 targets, or 99.61472% of the local 2B
training tokens. The full public corpus is larger than this local subset.
The corpus CSV uses zero-based batch indices: DNA batch 2,506 is the data for
training update 2,507.

| Full-batch gradient RMS | Value |
|---|---:|
| Mean | 5.57888 × 10⁻⁶ |
| Standard deviation | 8.74148 × 10⁻⁷ |
| Minimum | 4.39942 × 10⁻⁶ |
| Median | 5.27927 × 10⁻⁶ |
| 95th percentile | 7.42234 × 10⁻⁶ |
| 99th percentile | 9.43061 × 10⁻⁶ |
| Maximum: DNA batch | 1.53136 × 10⁻⁵ |

The DNA batch is the largest observed, at **2.90× the median**. Thirteen of
3,800 batches exceed 10⁻⁵. These are empirical batch statistics at this particular
checkpoint, not a universal threshold for harmful data or statistics of
individual sequence gradients. A large gradient alone does not establish
subsequent validation harm.

![Frozen-checkpoint gradient distribution](fixed-checkpoint.png)

[Every batch measurement](fixed-checkpoint-batches.csv) and
[statistics, coverage and checkpoint identity](fixed-checkpoint-statistics.json)
are included. Do not divide a four-GPU-run gradient by this eight-GPU-checkpoint
median: a matched RMS ratio must use the same model state.

## RMS while the model trains

The four-GPU reproduction records RMS before every optimizer update. The weights
evolve, so these observations do **not** form a fixed-model reference distribution.
The shared prefix has 2,506 updates:

| Training phase | Gradient RMS |
|---|---:|
| Median over first 250 updates | 2.09814 × 10⁻⁵ |
| Median over last 250 prefix updates | 5.43023 × 10⁻⁶ |
| Early maximum, at update 4 | 1.58940 × 10⁻⁴ |

The first-to-last median ratio is **3.86×**; the early maximum is about **29×**
the late median. Even before the DNA update, 480 prefix updates exceed 10⁻⁵.
Thus a single pooled training distribution would mix very different phases.
The DNA gradient is not the largest gradient over the entire training history;
its effect is assessed against the matched replacement and the separate
fixed-checkpoint survey above.

![Gradient RMS and loss during training](training.png)

[training.csv](training.csv) includes the shared prefix and both twenty-update
continuations. [training-rms-statistics.json](training-rms-statistics.json)
summarizes the three groups separately. The prefix is shared, not two independent
training runs. The frozen survey uses the original eight-GPU checkpoint; these
training measurements use the new four-GPU trajectory. GPU count and numerical
summation order can change the trajectory, despite using the same recipe and seed.
