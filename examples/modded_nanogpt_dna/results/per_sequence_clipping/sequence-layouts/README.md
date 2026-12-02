# Does per-sequence clipping still help when unusual windows are shuffled?

With the per-sequence cap fixed at **1.075**, peak excess validation loss fell by **69.0%** in the packed layout, **69.0–72.1%** in three random permutations, and **73.1%** with one unusual window per group. Every layout used the same training windows and the same model seed. The earlier packed run used the preceding batch’s 95th-percentile per-sequence norm, an unrounded cap of 1.0752113071925538, and gave a 72.4% reduction. These runs do not isolate the effect of rounding the cap.

| Layout at the trigger | Groups with unusual windows (of 32) | Peak ordinary | Peak per-sequence | Per-sequence reduction | Microbatch reduction |
|---|---:|---:|---:|---:|---:|
| Original packing | 3 | 0.000702 | 0.000218 | 69.0% | 82.5% |
| Random shuffle 101 | 17 | 0.000720 | 0.000206 | 71.4% | 27.4% |
| Random shuffle 202 | 19 | 0.000700 | 0.000217 | 69.0% | 18.9% |
| Random shuffle 303 | 20 | 0.000726 | 0.000203 | 72.1% | 16.9% |
| One unusual window per group | 26 | 0.000728 | 0.000196 | 73.1% | 9.7% |

Each loss is in nats per token. Excess loss is the original branch’s validation loss minus its matched donor-replacement branch’s loss at the same update. We took the largest excess over 20 updates for each method. Each percentage compares with ordinary training in the **same window order**. Per-sequence clipping lowered excess loss at all 20 updates in every layout. All microbatch comparisons used their previously fixed group cap, 0.2919550225138664. [All 100 paired update measurements](loss.csv) · [Curves and layout comparison](fixed-sequence-cap.png) · [Full diagnostics](summary.json)

![Excess loss in the one-per-group layout and peak excess loss reduction across all five layouts](fixed-sequence-cap.png)

## What was held fixed

We restored the saved update-2,506 model, optimizer and random states. At update 2,507 we clipped the gradient of each 1,024-token window to the norm cap of 1.075 before adding the gradients from 512 windows. The implementation processed 16 windows per GPU backward pass and computed a separate norm and weight for each. The original and donor branches used the identical layout. The next 19 updates used ordinary training on the same subsequent batches in every layout. We evaluated all 10,485,760 held-out tokens after every update. The five ordinary and microbatch-clipped controls come from the earlier matched experiment. [Earlier control runs](../microbatch/README.md)

The archived index arrays specify the exact permutations used before. We verified a full 512-index permutation and its hash for each layout. The replay checked that the inverse permutation restored both inputs and targets, checked that the same 26 passage windows differed from their corresponding donors, and recorded all 512 per-sequence norms at the trigger for each branch. The archived ordinary controls and the new runs used the same trigger hash and checkpoint. [Permutation checks](../microbatch/grouping-check.json) · [Per-window norms in original index order](window-norms.csv)

## Per-sequence clipping weights

| Layout | Clipped original windows (of 512) | Different clip decisions vs packed | Mean weight on the 26 passage windows |
|---|---:|---:|---:|
| Original packing | 111 | 0 | 29.5% |
| Random shuffle 101 | 111 | 0 | 29.5% |
| Random shuffle 202 | 111 | 0 | 29.5% |
| Random shuffle 303 | 111 | 0 | 29.5% |
| One unusual window per group | 111 | 0 | 29.5% |

At fixed weights in exact arithmetic, reordering the windows permutes their individually clipped gradients and preserves their sum. The implementation uses mixed precision and parallel reductions. The measured trajectories and the unclipped denominators can therefore vary slightly with order. The permutation seeds change a single batch at one checkpoint. They describe grouping sensitivity for this event.

## Reproduce

From the experiment repository, use the [previous checkpoint and data setup](../microbatch/README.md#reproduce) and set `root` to that directory. Each command uses two GPUs. The default branch option runs both the original and the donor continuation. The measurements here used `--branch original` and `--branch donor` in separate output directories, each restoring the same checkpoint.

```bash
ex=examples/modded_nanogpt_dna
orders="$ex/results/per_sequence_clipping/sequence-layouts/orders"
for layout in packed 101 202 303 spread; do
  for branch in original donor; do
    dir="$root/per-sequence-layouts/$layout-$branch"
    mkdir -p "$dir"
    torchrun --standalone --nproc_per_node=2 "$ex/shuffle_replay.py" "$root" "$dir" \
      --order-file "$orders/$layout.json" --arm sequence --sequence-cap 1.075 --branch "$branch"
  done
done
```

[Replay source](../../../shuffle_replay.py) · [Clipping implementation](../../../bk_clip.py)
