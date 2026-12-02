# GPU microbatch clipping on the FineWeb loss spike

Clipping each 16-window GPU microbatch reduced peak excess validation loss by **82.5%** when the unusual passage stayed together. With the same cap and windows, the reductions were **16.9–27.4%** in three random shuffles and **9.7%** when each unusual window occupied a separate microbatch. Microbatch clipping took **2.4% more time per update** than ordinary training on two RTX A6000s. These measurements cover one natural spike and one model seed.

## Same windows, same cap, different grouping

We restored the 162M model and optimizer states from update 2,506. The next batch contained 512 windows of 1,024 tokens, including 26 from the unusual passage. We fixed the cap at **0.2919550225138664**, the 95th percentile of the 32 microbatch gradient norms from the preceding batch at the checkpoint weights. Each norm uses the gradient of the mean token loss within a group. Each GPU clipped its local microbatch gradients before accumulation and cross-GPU summation. The optimizer received the result in its native summed-token units.

For each layout we ran four trajectories: ordinary and clipped training, each on the original batch and on a matched batch with the 26 donor replacements. Both branches in each pair received the same permutation. We changed only the trigger update and resumed ordinary training for 19 more updates. After each update we evaluated the same 10,485,760 held-out tokens. **Excess loss** is the original branch’s validation loss minus the matched donor branch’s loss, in nats per token. Each reduction below compares the two peaks for the same layout.

| Layout of the 26 passage windows | Groups occupied (of 32) | Peak excess, ordinary | Peak excess, clipped | Reduction in peak | Average weight on passage windows |
|---|---:|---:|---:|---:|---:|
| Original contiguous passage | 3 | 0.000702 | 0.000123 | **82.5%** | 14.6% |
| Random shuffle, seed 101 | 17 | 0.000720 | 0.000523 | **27.4%** | 64.8% |
| Random shuffle, seed 202 | 19 | 0.000700 | 0.000568 | **18.9%** | 69.1% |
| Random shuffle, seed 303 | 20 | 0.000726 | 0.000603 | **16.9%** | 72.1% |
| One passage window per group | 26 | 0.000728 | 0.000657 | **9.7%** | 81.3% |

Every window in a group receives the same clipping weight. With the passage packed together, its windows received an average weight of 0.146. Mixing each one with 15 ordinary windows raised that average to 0.813. The mean *unclipped* excess loss barely changed between those two layouts (0.000573 and 0.000572). Across the three random shuffles, clipping still helped, but most of the benefit seen in the packed layout disappeared. The shuffle seeds change the ordering of this one batch. [All 20 paired updates per layout](grouping-loss.csv) · [Group norms and weights](grouping-summary.json) · [Occupancies and window multiset hashes](grouping-check.json)

![Left: excess validation loss after the trigger for packed and deliberately spread windows. Right: peak loss reduction in all five layouts.](grouping.png)

For the deliberate spread we used 23 disjoint swaps, keeping one passage window in each of the three original groups. All layouts preserved every input/target window pair and the corresponding donor replacements. At the trigger, the cosine between the packed and spread gradients was **0.999999** for ordinary training, **0.697401** for microbatch clipping, and **0.999997** for per-sequence clipping. The per-sequence result here measures the gradient at the checkpoint. [Gradient comparisons](layout-gradients.json)

## Threshold and timing comparisons in the original layout

| Rule at the trigger | Peak excess loss (nats/token) | Reduction vs same-size ordinary control |
|---|---:|---:|
| Ordinary, 16 windows | 0.000702 | — |
| Per-sequence clipping, preceding 95th percentile | 0.000194 | 72.4% |
| 16 windows, preceding 95th percentile (0.2920) | 0.000123 | 82.5% |
| 16 windows, fixed cap 1.0 | 0.000315 | 55.2% |
| Ordinary, 8 windows | 0.000727 | — |
| 8 windows, preceding 95th percentile (0.4143) | 0.000118 | 83.8% |
| 8 windows, fixed cap 1.0 | 0.000219 | 69.9% |

The last row uses the group size and fixed threshold from the GPT-2 experiment in Nobile and Grohs. In our FineWeb replay the intervention lasted one update. Each row uses a fresh ordinary reference with the same physical microbatch size at the trigger. The per-sequence threshold was 1.0752113, calibrated on individual windows. [Per-update measurements](paired-loss.csv) · [Summary and numerical checks](summary.json) · [Nobile and Grohs, §4.3](https://arxiv.org/html/2605.02701v1#S4.SS3)

| Method | Median seconds/update | Peak allocated GiB/GPU |
|---|---:|---:|
| Ordinary, 16 windows | 2.867 | 8.63 |
| Microbatch clipping, 16 windows | 2.936 | 9.16 |
| Batched per-sequence clipping | 4.229 | 16.83 |
| Ordinary, 8 windows | 3.044 | 5.31 |
| Microbatch clipping, 8 windows | 3.160 | 5.86 |

Each median covers five warm trials on the same pair of RTX A6000s. We alternated timing order and included the forward and backward passes, accumulation, cross-GPU reduction, optimizer step and device synchronization. The separate pass used to calibrate the percentile cost 2.89 s for 16-window groups and 3.17 s for 8-window groups. [16-window trials](timing-16.json) · [8-window trials](timing-8.json) · [Calibration trials](calibration-timing.json)

## Reproduce

From the repository root, follow the [checkpoint and data setup](../bookkeeping/README.md#reproduce) through the first training replay. Use the same `root` directory with the FineWeb data, two-rank checkpoint and per-sequence calibration. The commands below apply the measured 16-window cap to both packed and spread layouts. The [shuffle driver](../../../shuffle_replay.py) pins the same cap and checks the input/target permutation on both branches.

```bash
ex=examples/modded_nanogpt_dna
out="$root/microbatch-results"
cap=0.2919550225138664
run2() { torchrun --standalone --nproc_per_node=2 "$@"; }

run2 "$ex/microbatch_replay.py" "$root" "$out/packed" \
  --size 16 --arms ordinary p95 fixed1 sequence --timing --frozen-cap "$cap"
run2 "$ex/microbatch_replay.py" "$root" "$out/spread" \
  --size 16 --arms ordinary p95 --layout spread --frozen-cap "$cap"
for seed in 101 202 303; do
  for arm in ordinary clip; do
    dir="$out/shuffle-$seed-$arm"
    mkdir -p "$dir"
    run2 "$ex/shuffle_replay.py" "$root" "$dir" --seed "$seed" --arm "$arm"
  done
done

run2 "$ex/microbatch_replay.py" "$root" "$out/eight" \
  --size 8 --arms ordinary fixed1 p95 --timing
mkdir -p "$out/calibration"
run2 "$ex/time_microbatch_calibration.py" "$root" "$out/calibration"
(cd "$ex" && python -m unittest -v test_microbatch_replay test_bk_clip test_clipping_replay)
```

For each arm, subtract the donor loss from the original loss at the same update, then take the maximum of the 20 differences. The reported percentage is one minus the clipped peak divided by the same layout’s ordinary peak, expressed as a percentage. [Replay driver](../../../microbatch_replay.py) · [Gradient and permutation tests](../../../test_microbatch_replay.py)
