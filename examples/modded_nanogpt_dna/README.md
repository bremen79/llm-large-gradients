# FineWeb DNA batch: paired training continuations

At update 2,507 both modded-nanogpt continuations start from identical model and optimizer states. One uses the original FineWeb batch. The other replaces the 26 DNA-associated windows with ordinary text from the same batch. Both use the same nineteen subsequent batches.

![Validation loss and gradient around the DNA batch](results/comparison.png)

Keeping the DNA windows made the full-batch gradient **2.80 times as large** (right). Validation loss on that branch peaked two updates later, just **0.00080 nats per token** above its value before the DNA arrived (left). Blue shows the original batch and orange its replacement.

The 2.80× comparison includes the prose surrounding the DNA because the control replaces entire windows. In a separate run, replacing only the nucleotides gave a **2.63×** ratio.

## Recorded results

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

The table gives the four-GPU run. For comparison, an eight-GPU run with the same seed gave a 2.76× gradient ratio and a peak validation increase of 0.00108 nats per token.

## Clipping the same batch

These clipping experiments and the batched per-sequence implementation were
contributed by [Jason Lee (@jasondlee88)](https://github.com/jasondlee88).
Clipping each GPU microbatch before accumulating its gradient follows the
mini-batch clipping method proposed by Davide Nobile and Philipp Grohs in
[Robust and Fast Training via Per-Sample Clipping, §4.3](https://arxiv.org/pdf/2605.02701).

Clipping each sequence's gradient reduced peak excess validation loss by
**69.0–73.1%** across five layouts of the same batch. Clipping a whole 16-window
GPU microbatch reduced it by **82.5%** when the DNA windows stayed together,
but only **9.7%** when they were spread one per group.

| Trigger layout | Groups with DNA windows | Per-sequence reduction | Microbatch reduction |
|---|---:|---:|---:|
| Packed | 3 | 69.0% | 82.5% |
| Shuffle 101 | 17 | 71.4% | 27.4% |
| Shuffle 202 | 19 | 69.0% | 18.9% |
| Shuffle 303 | 20 | 72.1% | 16.9% |
| One DNA window per group | 26 | 73.1% | 9.7% |

Each layout compares ordinary training, per-sequence clipping and microbatch
clipping from the same model, optimizer and RNG state. Each method has an
original-DNA and donor-replacement branch with the same window order. Clipping
is applied only at update 2,507; the next nineteen updates are ordinary training.
Excess loss is the original branch's full validation loss minus its matched donor
branch's loss. Each percentage compares the largest excess over those twenty
updates with ordinary training in that layout. This is one event and one model
seed; the three shuffle seeds change only the order of the trigger batch.

![Clipping under different window layouts](results/clipping/comparison.png)

The [combined measurements](results/clipping/loss.csv) and
[summary](results/clipping/summary.json) preserve the author's recorded two-GPU
runs. The fixed caps are **1.075** for individual sequence mean-loss gradients
and **0.2919550225138664** for microbatch mean-loss gradients, derived from the
preceding batch's 95th-percentile norms. The implementation uses one batched
backward per 16 windows to obtain separate per-sequence clipping weights.
Repeated embedding indices are coalesced before their norm is calculated.
Mixed-precision arithmetic makes the two clipping implementations approximate;
the PR's matched-physical-batch autograd check found 0.15% relative vector error.

### Update cost

Jason's original benchmark used **two RTX A6000 GPUs**, a 524,288-token global
batch and physical microbatches of 16 windows. Medians over five warm trials were:

| Method | Seconds per update | Overhead vs ordinary training |
|---|---:|---:|
| Ordinary training | 2.867 | — |
| GPU microbatch clipping | 2.936 | **2.4%** |
| Batched per-sequence clipping | 4.229 | **47.5%** |

Per-sequence clipping reconstructs individual parameter-gradient contributions
to calculate a norm and weight for each window. Microbatch clipping uses the
already computed group gradient and adds one norm and scaling operation per
group. Its lower cost comes with the grouping sensitivity shown above.

The timer included forward/backward computation, accumulation, cross-GPU
reduction, the optimizer step and device synchronization. It excluded validation,
compilation, the shared training prefix and cap calibration. Estimating the
16-window percentile cap took a separate **2.89 s** once; the current reproduction
uses the published fixed caps. These are historical measurements from the
original PR, with a per-sequence cap of 1.0752113071925538, and have not been
remeasured after the minimal refactoring.
[Timing trials](https://github.com/jasondlee88/llm-large-gradients/blob/0dd3286e84a95a45074d687941c01a63dfacb5af/examples/modded_nanogpt_dna/results/per_sequence_clipping/microbatch/timing-16.json)
and [calibration trials](https://github.com/jasondlee88/llm-large-gradients/blob/0dd3286e84a95a45074d687941c01a63dfacb5af/examples/modded_nanogpt_dna/results/per_sequence_clipping/microbatch/calibration-timing.json)
remain available at the recorded commit. These update times do not include the
cost of evaluating the full validation set after every replay update.

### Reproduce the clipping comparison

After downloading the data as below, reproduce the comparison with:

```bash
torchrun --standalone --nproc_per_node=2 \
  examples/modded_nanogpt_dna/reproduce.py --compare-clipping \
  --output runs/dna-clipping
```

This option uses two GPUs and 16-window microbatches, including during the
shared training prefix and validation. It trains once through update 2,506 and
holds the complete branch state in RAM for all thirty continuations. It writes
`loss.csv`, `summary.json`, `comparison.png`, the training-RMS log and `run.json`
with source, permutation and branch-state hashes. No checkpoints or gradient
vectors are saved. The original command below keeps its 64-window microbatches
and two continuations. The full two-GPU training replay has not been rerun after
this refactoring; bundled numerical results and the figure are unchanged.

## RMS during training

![Full training gradient RMS and loss](results/training.png)

The figure records RMS
before every optimizer update and training loss on the same batches. Its upper
panel uses a logarithmic scale. RMS generally decreases during training; the
orange spike is the DNA batch at update 2,507. The green continuation replaces
the DNA-associated windows.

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
optimizer state. The prefix is shared, not two independent training runs.

## Locating garbled FineWeb text

In a separate measurement, nine consecutive windows from Holly S. Atkins’s 2011 dissertation occupied **1.76%** of a batch and accounted for **35.9%** of its gradient along the full batch’s gradient direction. The measurement uses batch 2,328 at the checkpoint after 2,506 updates. The windows mix ordinary prose with garbled characters already present in FineWeb. The attribution covers both. PDF or font extraction could explain the garbling; its origin is uncertain.

To recover the original batch, its complete document and the nine decoded windows:

```bash
python examples/modded_nanogpt_dna/recover_garbled_text.py
```

This downloads 1,048,578 bytes from the pinned public token shard, without model
weights. It verifies the batch, the full 466,029-character document and each
window before writing to `runs/fineweb-garbled-text/`. Use `--output DIRECTORY`
for another location. `batch-tokens.npy` contains 524,289 uint16 IDs including
lookahead: reshape `ids[:-1]` and `ids[1:]` to `(512, 1024)` for inputs and targets.

For upstream lookup, use the document ID and checksum in the [locator record](fineweb-garbled-text.json). The historical row number now points to another document.

## Run

From the repository root, use the environment described in the main README:

```bash
python examples/modded_nanogpt_dna/data.py
torchrun --standalone --nproc_per_node=8 \
  examples/modded_nanogpt_dna/reproduce.py
```

Use **1, 2, 4 or 8 BF16-capable CUDA GPUs**. Eight A100 80 GB cards are the
reference configuration; the training prefix alone took about **19 minutes** on
that machine. Compilation, validation and the paired continuations add time.
With fewer GPUs, the script accumulates 64-window microbatches to preserve the
original global batch. For example, select four free GPUs with
`CUDA_VISIBLE_DEVICES=0,1,2,3` and change `--nproc_per_node=8` to
`--nproc_per_node=4`. Gradient summation order changes with GPU count, so the
numerical trajectory can differ from the reference run.

Downloads use about **2.67 GB**: checksummed prefixes of fourteen original
training shards and one validation shard, rather than the full corpus. Byte-range
downloads resume after interruption. New downloads go to
`cache/modded-nanogpt-dna/`; new run outputs go to `runs/modded-nanogpt-dna/`.
Both are ignored by Git. The bundled `results/` directory contains the published
measurements, not a working output directory. Choose other locations with
`--data DIRECTORY` on both commands and `--output DIRECTORY` on the trainer.
An existing directory of complete original shards is also accepted. Use a new
output directory for each run.

The recorded four-GPU run took 39 minutes including both continuations and validation. The trainer keeps the branch point in RAM.

## What is reproduced

- The unmodified entry-6 architecture and Muon implementation, including its
  rational logit softcap and twelve Newton–Schulz iterations.
- Seed 42; 12 layers, width 768; 162,354,816 parameters; 512 windows × 1,024 targets
  per global update.
- Muon for transformer matrices and the original auxiliary AdamW for embeddings,
  output head and vectors. Its weight decay is zero; Muon's is 0.025.
- The original 3,375-update learning-rate schedule, even though this experiment
  stops early. Gradients supplied to the optimizers remain token-loss **sums**.
- The original contiguous FineWeb token order, including dropped shard tails,
  and the original 10,485,760-target validation prefix.

After 2,506 training updates, the script copies model weights, every rank's owned
Muon momentum, auxiliary optimizer state and RNG state into RAM. It runs two
20-update branches, restoring that state before each:

1. **DNA:** consume the original next batch, then the following nineteen batches.
2. **Replacement:** replace global windows 219–244 with windows 27–52 from that
   same batch, then consume the exact same nineteen following batches. These
   are rank-3 and rank-0 windows 27–52, respectively, in the eight-GPU layout.

Both inputs and next-token targets are replaced. These 26 windows occupy
**26,624 / 524,288 = 5.078125%** of global target positions.

The trigger is original update 2,507: `fineweb_train_000014.bin`, token offset
18,874,368. Its raw token hash is checked before branching. Tokens are used
directly, without decoding or retokenization.

## Outputs and provenance

The bundled files in [results/](results/) are:

- [training.csv](results/training.csv): full-batch mean-token-loss gradient RMS
  and training loss before every update, including the prefix and both branches.
- [training-rms-statistics.json](results/training-rms-statistics.json): separate
  statistics for the prefix and the two continuations.
- [training.png](results/training.png): the full trajectory, shown above.
- [measurements.csv](results/measurements.csv): branch training loss, gradient RMS
  before each update and validation loss after each update.
- [comparison.png](results/comparison.png): the continuation close-up above.
- [summary.json](results/summary.json): the matched RMS ratio, validation peak,
  maximum paired excess and first return to the pre-DNA validation value.
- [run.json](results/run.json): recipe, runtime and source hashes.
- [dna-sample.txt](results/dna-sample.txt) and
  [dna-sample.json](results/dna-sample.json): the 26 original input windows decoded
  with GPT-2's tokenizer, with token positions and hashes. This is a contiguous
  26,624-token, 54,954-character excerpt, not the complete biological document.
- [results/provenance.json](results/provenance.json): measurement and artifact
  provenance, including current released source hashes.

A new run also writes `progress.jsonl` with prefix validation measurements.
RMS is measured across all trainable parameters before optimizer transformations;
logging does not rescale the summed gradients consumed by the optimizers.

The source [provenance.json](provenance.json) pins the public dataset revision,
token-prefix hashes, trigger location and original logged trainer's source URL
and hash. [native.py](native.py) copies its model and Muon definitions unchanged.
The original MIT notice is retained in
[LICENSE.modded-nanogpt](LICENSE.modded-nanogpt); the surrounding reproduction code
uses the repository's MIT license.
