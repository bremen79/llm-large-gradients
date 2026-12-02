# How much did the repeated passage matter, and what did clipping cost?

At update 2,507, 26 of 512 windows came from the unusual passage in the FineWeb example. Together they accounted for **83.6% of the batch gradient along its update direction before optimization**. The largest single window accounted for **3.8%**. Clipping each window before averaging reduced peak excess validation loss by **73%** in this replay. The batched implementation took **4.29 seconds per clipped update**, compared with **2.94 seconds for an ordinary update**.

## Influence of a few windows

For each window, we took the dot product of its gradient with the summed batch gradient and divided by the squared norm of that sum. These signed shares add to one up to rounding. They describe the gradient supplied to the optimizer. Muon and AdamW subsequently transform that gradient.

| Share of the batch gradient | Trigger | Donor-replacement control | Held-out median | Held-out range |
|---|---:|---:|---:|---:|
| Largest single signed share | 3.8% | 1.2% | 0.5% | 0.4–2.0% |
| Sum for the 26 largest signed shares | 83.6% | 11.6% | 9.9% | 9.0–17.9% |
| Sum for the 26 largest gradient norms | 83.2% | 8.6% | 7.2% | 5.9–16.8% |

We split the released validation shard, in order, into 20 nonoverlapping batches of 512 windows and measured every window at the same checkpoint. Even choosing the 26 windows with the largest signed shares in each held-out batch, the maximum was 17.9%. This comparison covers one shard at one checkpoint. How often such events occur during pretraining remains open. [Per-window norms and signed shares](dominance/survey.json)

## Effect on validation loss

Each branch started at the saved update-2,506 checkpoint. Within each pair, one branch saw the unusual batch and the other saw the published donor replacements. Both received the same clipping rule at update 2,507 and ordinary training on the next 19 updates. We set the cap to **1.0752113**, the empirical 95th percentile of the 512 individual gradient norms in the preceding training batch, at the checkpoint weights. Each gradient used the mean next-token loss of one 1,024-token window. This cap uses only information available before the unusual batch arrives. [Calibration data](../calibration.json)

Excess loss is the original branch’s full validation loss minus its paired donor branch’s loss, in nats per token. We evaluated all 10,485,760 validation tokens after each of the 20 updates.

| Method at update 2,507 | Mean excess loss | Peak excess loss |
|---|---:|---:|
| Ordinary training | 0.000578 | 0.000715 |
| Explicit per-sequence clipping | 0.000135 | 0.000204 |
| Batched per-sequence clipping, 16 windows | 0.000126 | 0.000193 |

The batched method reduced peak excess loss by 72.9%. The original branch’s **absolute** validation loss was also lower than with ordinary training at all 20 updates. The small difference between the two clipping implementations comes from a single event and seed. [All 120 validation measurements](validation/trajectories.json)

![Left panel shows excess validation loss over 20 updates. Right panel shows the signed share of the 26 highest-norm windows in the trigger, control and held-out batches.](loss-and-influence.png)

## Cost and numerical agreement

| Method | Median seconds/update | Peak allocated GiB/GPU |
|---|---:|---:|
| Ordinary, 16 windows per physical microbatch | 2.94 | 8.65 |
| Explicit, one backward pass per window | 11.31 | 2.77 |
| Batched clipping, 16 windows per microbatch | 4.29 | 16.87 |
| Batched clipping, 8 windows per microbatch | 4.52 | 9.33 |

Each median uses four warm trials on the same 512-window update of the 162M model on two RTX A6000s. Timing includes the forward and backward passes, distributed reduction, optimizer step and device synchronization. The fastest batched method used **46% more time per update than ordinary training** and was **2.64 times as fast as explicit clipping**. A second timing of the integrated replay gave 2.93, 10.58 and 4.27 seconds, respectively, for ordinary, explicit and 16-window batched clipping. The one-time cap calibration took a separate 10.78 seconds with explicit gradients or 3.97 seconds with the optional batched norm calculation. [All timing trials](timing/benchmark.json) · [Integrated timing repeat](integrated/benchmark.json) · [Calibration trials](calibration/calibration-timing.json)

The implementation reuses activations and output derivatives from one backward pass per microbatch to compute a norm and clipping weight for each window. It sums repeated embedding indices within each window before computing the norm. In the mixed-precision trigger batch, the clipped gradient had cosine 0.998812 and 4.88% relative vector error against the one-window implementation. The two methods agreed on 511 of 512 clipping decisions. An independent autograd check on 32 windows at the same physical batch size gave 0.1507% relative error. Relative error is the norm of the difference divided by the reference gradient norm. [Backend](../../../bk_clip.py) · [Matched-batch autograd comparison](fidelity/same-batch.json) · [Bu et al., ICML 2023](https://proceedings.mlr.press/v202/bu23a.html)

## Reproduce

From the repository root, use the [upstream environment](../../../../../README.md). The recorded runs used PyTorch 2.11.0+cu128 and seed 42. The replay saves per-rank checkpoint files and optimizer diagnostics. Allow about 150 GiB for the full setup.

```bash
ex=examples/modded_nanogpt_dna
root="$PWD/runs/bookkeeping-study"
python "$ex/data.py" --data "$root/fineweb"
run2() { torchrun --standalone --nproc_per_node=2 "$@"; }

run2 "$ex/clipping_replay.py" --data "$root/fineweb" --prefix "$root/replay-prefix" \
  --output "$root/runs/replay-dense-01/replay" --micro 16 --steps 20 \
  --modes raw seq_once seq_p95_once batch_once --dense-validation

mkdir -p "$root"/{timing,validation,dominance,fidelity,calibration}
run2 "$ex/benchmark_bk.py" "$root" "$root/timing"
run2 "$ex/benchmark_bk.py" "$root" "$root/validation" --validation --modes ordinary explicit direct-16
run2 "$ex/benchmark_bk.py" "$root" "$root/calibration" --calibration
run2 "$ex/bk_survey.py" "$root" "$root/dominance"
run2 "$ex/bk_fidelity.py" "$root" "$root/fidelity"
(cd "$ex" && python -m unittest -v test_bk_clip test_clipping_replay)
```

To use 16-window batched clipping in the training replay, pass `--clip-backend bk --clip-micro 16` to `clipping_replay.py` and choose the `seq_p95_once` mode after `raw`. Add `--fast-calibration` to estimate the cap with the batched norm calculation. The reported loss comparisons used the same explicit cap for every backend.
