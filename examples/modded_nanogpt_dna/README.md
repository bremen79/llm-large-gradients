# The motivating DNA experiment

This example trains the historical **modded-nanogpt Track-3 entry-6** model from
scratch, then compares two continuations from the same model and optimizer state.
It downloads no weights and saves no checkpoints. The branch point stays in RAM.

The recorded reproduction found a **2.80× full-batch gradient RMS** for the
natural DNA-containing FineWeb batch compared with replacing its DNA-associated
windows. Validation loss briefly rose by **0.00080 nats/token** above its pre-DNA
value. The [main README](../../README.md) shows the full training RMS trace,
including the DNA spike at update **2,507**. This directory contains the
reproduction scripts and their [recorded outputs](results/).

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
**26,624 / 524,288 = 5.078125%** of global target positions. The control replaces
entire windows, including surrounding text. The earlier nucleotide-only control
gave a separate 2.63× ratio; it is not the control implemented here.

The trigger is original update 2,507: `fineweb_train_000014.bin`, token offset
18,874,368. Its raw token hash is checked before branching. Tokens are used
directly, without decoding or retokenization.

## Recorded results

The bundled from-scratch run uses four A100 80 GB GPUs and takes **39 minutes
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

The close-up compares validation loss after each update (left) and full-batch
mean-token-loss gradient RMS before each update (right). Blue is the original
DNA batch; orange is the replacement. The dashed line marks the pre-DNA
validation loss.

![DNA and replacement continuations](results/comparison.png)

An earlier eight-GPU seed-42 run gave a 2.76× ratio, a +0.00108 validation-loss
peak and a maximum paired excess of 0.00075. These are separate historical
observations, not the numbers plotted here. Results need not be bitwise identical
across hardware or software versions. This natural-data example is separate
from the searched Pythia/OLMo payloads in the main pipeline.

## RMS during training

The [full training figure in the main README](../../README.md) records RMS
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

The separate [garbled-text locator](fineweb-garbled-text.json) records nine
contributing windows in `fineweb_train_000013.bin`: global batch 2,328, windows
199–207. All indices are zero-based; ranges are half-open and shard token offsets
exclude the 1,024-byte binary header. This is a different batch from the DNA
example. The record includes the source document ID, URL and full-text hash,
individual gradient measurements, signed contributions, exact token and document
character ranges, and preceding twenty characters for each window.

To recover the original batch, its complete document and the nine decoded windows:

```bash
python examples/modded_nanogpt_dna/recover_garbled_text.py
```

This downloads 1,048,578 bytes from the pinned public token shard, without model
weights. It verifies the batch, the full 466,029-character document and each
window before writing to `runs/fineweb-garbled-text/`. Use `--output DIRECTORY`
for another location. `batch-tokens.npy` contains 524,289 uint16 IDs including
lookahead: reshape `ids[:-1]` and `ids[1:]` to `(512, 1024)` for inputs and targets.

The document is Holly S. Atkins's 2011 dissertation. Its garbled text exactly
matches the saved upstream FineWeb record; it was not introduced by our decoding.
The historical filter row number 1,682,704 currently resolves to another record
in the rows API, so use the document ID, source URL and checksum to identify it.
PDF/font extraction damage remains a hypothesis. The selected windows account
for **35.92% of the batch's squared gradient norm** under the recorded signed
attribution; this is not proof that every character or window independently
causes a validation-loss bump. These are earlier diagnostic measurements, not
additional spikes measured in the training trace above.

## Outputs and provenance

The bundled files in [results/](results/) are:

- [training.csv](results/training.csv): full-batch mean-token-loss gradient RMS
  and training loss before every update, including the prefix and both branches.
- [training-rms-statistics.json](results/training-rms-statistics.json): separate
  statistics for the prefix and the two continuations.
- [training.png](results/training.png): the full trajectory, displayed in the
  main README.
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
