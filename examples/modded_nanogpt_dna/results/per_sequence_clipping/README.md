# Per-sequence clipping on the FineWeb trigger

The [fixed-cap per-sequence comparison](sequence-layouts/README.md) tests each window separately on those same five layouts, including one passage window per microbatch.

The [GPU microbatch clipping experiment](microbatch/README.md) compares the same 26 passage windows packed together, randomly shuffled, and spread one per group, with the cap held fixed.

The [batched clipping follow-up](bookkeeping/README.md) benchmarks a faster implementation and measures how often a few windows dominate the batch gradient in a held-out shard.

Clipping each sequence before averaging reduced peak excess validation loss by **72%** on the FineWeb batch at update 2,507. We replayed this batch from the same weights, optimizer states and RNG state in each branch. The unusual batch touched 26 of 512 windows. Its matched control used the original example’s 26 donor replacements. Each pair used the same clipping rule on that update and ordinary training on the next 19 updates.

![Full-validation loss on the original branch minus its matched replacement branch at each of 20 updates](paired_full_validation_excess.png)

Excess loss is the original branch’s loss minus its matched control’s loss, in nats per token. We evaluated the full 10,485,760-token validation set after each update. Each row summarizes one seed and one trigger.

| Rule at update 2,507 | Mean excess loss | Peak excess loss |
|---|---:|---:|
| Ordinary training | 0.000577 | 0.000726 |
| Per-sequence cap at twice the clean median | 0.000271 | 0.000325 |
| Per-sequence cap at the clean 95th percentile | 0.000129 | 0.000202 |
| Whole-batch cap | 0.000777 | 0.002108 |

At the trigger, each window contributes the gradient of its mean next-token loss. We computed its Euclidean norm over all trainable parameters and scaled it down to the cap if it exceeded it. The gradients kept their original token weights in the distributed sum. Muon and AdamW received the result in their native summed-token units.

Both sequence caps were fixed at the trigger checkpoint using the **preceding** 512-window batch. The 95th percentile was **1.0752113** and twice the median was **1.9340236**. The whole-batch cap was the preceding batch’s gradient norm. The 95th-percentile rule also lowered absolute validation loss on the original trajectory at all 20 updates. Its clean-control loss stayed within 0.000047 nats/token of ordinary training on the clean branch. Choosing a cap for routine training requires evidence across more events and seeds. [Per-update losses](full_validation.csv) · [Calibration norms](calibration.json)

## Compute cost

With two RTX A6000 GPUs and 512 sequences of 1,024 tokens per update, the median ordinary update took **2.81 s** and the explicit per-sequence update took **10.84 s** (3.86 times as long). Ordinary training used physical microbatches of 16 sequences per rank. Per-sequence clipping used one sequence per backward pass. Each method was timed four times after warm-up at the same checkpoint and on the same batch. The timer included gradient computation, distributed reduction, and the optimizer step. A separate pass to estimate the cap took 10.73 s. [Individual timings](step_timing.json)

## Reproduce

From the repository root, use the environment in the [main README](../../../../README.md). The run used PyTorch 2.11.0+cu128, two RTX A6000 GPUs, seed 42 and upstream commit `93d11fef6e1a2a2acc3c70a8b745e6e7b649ca14`.

```bash
example=examples/modded_nanogpt_dna
python "$example/test_clipping_replay.py"
python "$example/data.py" --data runs/fineweb-data
torchrun --standalone --nproc_per_node=2 "$example/clipping_replay.py" \
  --data runs/fineweb-data --prefix runs/clipping-checkpoints \
  --output runs/clipping-replay --micro 16 --steps 20 \
  --modes raw seq_once seq_p95_once batch_once --dense-validation
```

The driver trains through update 2,506, saves the branch checkpoint, then restores it for each continuation. Allow about 150 GiB for data, checkpoints and saved optimizer diagnostics in this configuration. The full validation losses are in `full_validation_loss` in each rule’s `*_dna.csv` and `*_clean.csv` files. Subtract the clean value from the original value at the same update to recover the plotted curve.
