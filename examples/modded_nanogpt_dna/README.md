# The motivating DNA example, without a weight download

This example trains the historical **modded-nanogpt Track-3 entry-6** model from
scratch, then compares two continuations from the same model and optimizer state.
It downloads no weights and saves no checkpoints. The branch point stays in RAM.

In our earlier seed-42 run, the natural DNA-containing batch produced a
**2.76× full-batch gradient RMS** relative to replacing its DNA windows. Validation
cross-entropy briefly rose by **0.00108 nats/token** above its pre-DNA value;
the maximum excess over the replacement continuation was **0.00075**.
These are historical observations, not guaranteed bitwise results on other
hardware or software versions. The validation bump is small, despite the larger
gradient. This natural-data example is separate from the searched Pythia/OLMo
payloads in the main pipeline.

The [recorded four-GPU reproduction](../../modded-nanogpt-dna-results/) with
per-update RMS logging gives a 2.80× ratio and a +0.00080 validation bump. Training
RMS changes strongly with phase, so the results emphasize the fixed-checkpoint
reference distribution while retaining the complete training curve.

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
downloads resume after interruption. Data live in `cache/modded-nanogpt-dna/`;
results live in `runs/modded-nanogpt-dna/`. Both are ignored by Git. Choose other
locations with `--data DIRECTORY` on both commands and `--output DIRECTORY` on
the trainer. An existing directory of complete original shards is also accepted.
Use a new output directory for each run.

To also gather a **fixed-checkpoint reference distribution**, pass `--survey`
to both commands:

```bash
python examples/modded_nanogpt_dna/data.py --survey
torchrun --standalone --nproc_per_node=8 \
  examples/modded_nanogpt_dna/reproduce.py --survey
```

This downloads about **4.01 GB** in total and adds a full forward/backward pass
over 3,800 batches from twenty training shards, at the frozen update-2,506 model.
It uses the original survey's 32-window microbatches, performs no optimizer
updates during the scan, then restores the in-memory state for the two
continuations. `fixed-checkpoint-batches.csv`, `fixed-checkpoint-statistics.json`
and `fixed-checkpoint.png` contain that distribution. Training RMS evolves with
the model, so use the frozen distribution for comparisons across corpus batches.

## What is reproduced

- The unmodified entry-6 architecture and Muon implementation, including its
  rational logit softcap and twelve Newton–Schulz iterations.
- Seed 42; 12 layers, width 768; 512 windows × 1,024 targets per global update.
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
2. **Replacement:** replace rank-3 windows 27–52 with rank-0 windows 27–52 from
   that same batch, then consume the exact same nineteen following batches.

Both inputs and next-token targets are replaced. These 26 windows occupy
**26,624 / 524,288 = 5.078125%** of global target positions. The control replaces
entire windows, including surrounding text. The earlier nucleotide-only control
gave a separate 2.63× ratio; it is not the control implemented here.

The trigger is original update 2,507: `fineweb_train_000014.bin`, token offset
18,874,368. Its raw token hash is checked before branching. Tokens are used
directly, without decoding or retokenization.

## Outputs and provenance

`training.csv` records the full-batch mean-token-loss gradient RMS and training
loss **before every optimizer update**, including the entire 2,506-update prefix
and both continuations. `training-rms-statistics.json` summarizes the prefix and
the two continuations separately; the weights evolve during these measurements.
`training.png` plots RMS and training loss over the full trajectory. These
statistics differ from a corpus survey at one fixed checkpoint. The prefix is
shared; do not count it twice by pooling both continuations as independent runs.

`measurements.csv` records each branch's training loss, validation loss after
each update, and **full global-batch gradient RMS before the optimizer step**.
RMS is reported for the mean token loss across all trainable parameters; logging
does not rescale the summed gradients consumed by the optimizers.
`comparison.png` plots validation loss and gradient RMS. `summary.json` gives the
initial RMS ratio, validation peak, maximum paired excess, and first return to
the pre-DNA validation value within the twenty updates. A first crossing does not
establish permanent recovery. `progress.jsonl` includes prefix validation, and
`run.json` records the recipe, runtime and source hashes. `dna-sample.txt` saves
the original 26 DNA-associated input windows, decoded with GPT-2's tokenizer;
`dna-sample.json` records their scope, token positions and hashes. They form a
contiguous excerpt, not the complete biological document.

[provenance.json](provenance.json) pins the public dataset revision, token-prefix
hashes, trigger location and the original logged trainer's source URL and hash.
[native.py](native.py) copies its model and Muon definitions unchanged.
The original MIT notice is retained in
[LICENSE.modded-nanogpt](LICENSE.modded-nanogpt); the surrounding reproduction code
uses the repository's MIT license.
