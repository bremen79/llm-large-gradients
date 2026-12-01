# The motivating DNA experiment

The original DNA-containing FineWeb batch produces a larger full-batch gradient
than a matched replacement batch, followed by a small validation-loss bump.
The [reproduction scripts](../examples/modded_nanogpt_dna/) train from scratch,
retain the branch state in RAM, and save no checkpoints.
Full-batch gradient RMS is recorded before every optimizer update.
The [main README](../README.md) shows the full training trajectory, including
the DNA gradient spike. Training statistics and the continuation close-up are
provided below.

The model uses the historical modded-nanogpt Track-3 entry-6 architecture and
optimizers: Muon for transformer matrices and auxiliary AdamW for the other
parameters. The global batch contains 512 windows × 1,024 targets. Gradient RMS
is measured over all 162,354,816 parameters, before optimizer transformations,
for the mean token loss. Both branches retain the original learning-rate
schedule and optimizer history.

## RMS while the model trains

The four-GPU reproduction records full-batch mean-token-loss gradient RMS
**before every optimizer update** and training loss on the same batches. The
upper panel in the [main README's training figure](../README.md) uses a
logarithmic scale. RMS generally decreases during training;
the orange spike is the DNA batch at update **2,507**, followed by nineteen
ordinary batches. The green continuation replaces the DNA-associated windows.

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
its effect is assessed against the matched replacement at the same model and
optimizer state.

[training.csv](training.csv) includes the shared prefix and both twenty-update
continuations. [training-rms-statistics.json](training-rms-statistics.json)
summarizes the three groups separately. The prefix is shared, not two independent
training runs. GPU count and numerical summation order can change the trajectory,
despite using the same recipe and seed.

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

The close-up below compares validation loss after each update (left) and gradient
RMS before each update (right). Blue is the original DNA batch; orange is the
replacement. The dashed line marks the pre-DNA validation loss.

![DNA and replacement continuations](comparison.png)

[Every continuation measurement](measurements.csv), [summary](summary.json),
[run metadata](run.json) and [artifact provenance](provenance.json) are included.

[dna-sample.txt](dna-sample.txt) contains the exact original 26 input windows,
decoded with GPT-2's tokenizer. The excerpt contains 26,624 tokens and 54,954
characters. It is not the complete biological document. Token locations and
hashes are in [dna-sample.json](dna-sample.json); the reproducer downloads the
original token IDs and never retokenizes this text for training.
