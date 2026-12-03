# Full-batch gradient sensitivity in language models

**Francesco Orabona**

This repository measures how replacing a small fraction of a language-model training batch changes its parameter gradient. The sequence search and alignment experiments hold the model weights fixed. The DNA experiments also follow subsequent training updates and compare per-sequence and GPU microbatch gradient clipping.

| Experiment | Comparison | Result |
|---|---|---|
| [Sequence search](ALGORITHM.md) | Replace 1% of scored positions with a repeated common-word pattern; average over ten held-out batches | *season than* gives 223× the original gradient norm on Pythia 1B; *with* gives 334× on OLMo 1B. Mean Pythia 1B loss falls from 2.118 to 2.106 nats/token. |
| [Prediction-gradient alignment](examples/prediction_gradients/README.md) | One full Pythia 1B *season than* window and ten original windows | Averaging preserves 99.8% of the mean individual gradient length in the repeated window versus a median of 3.1% in the controls. |
| [DNA in FineWeb](examples/modded_nanogpt_dna/README.md) | Paired modded-nanogpt continuations replacing 26 of 512 windows at update 2,507; compare clipping across five layouts of the same batch | The original batch gives 2.80× the replacement batch's gradient norm and a temporary validation-loss increase of 0.00080 nats/token. Per-sequence clipping reduces peak excess validation loss by 69–73% across layouts; microbatch clipping depends strongly on packing. |

The clipping reductions compare the peak original-minus-replacement validation-loss gap with ordinary training in the same layout. They concern one DNA event and one model seed.

The clipping experiments and batched per-sequence implementation were contributed
by [Jason Lee (@jasondlee88)](https://github.com/jasondlee88). Clipping each GPU
microbatch before gradient accumulation follows the method proposed by Davide
Nobile and Philipp Grohs in
[Robust and Fast Training via Per-Sample Clipping, §4.3](https://arxiv.org/pdf/2605.02701).

## Fixed-checkpoint results

For a batch $B$ with $m$ equally weighted windows, let $g(B)=m^{-1}\sum_{i=1}^m \nabla_\theta \ell_i(\theta)$, where $\ell_i$ is the mean next-token loss in window $i$. The reported ratio is $\|g(B')\|_2/\|g(B)\|_2$ for modified batch $B'$ at the same parameters. Dividing each norm by the square root of the parameter count gives the same ratio in RMS units.

The table reports mean ratios across ten held-out batches at 5% replacement. The model reports give results from 1% through 10%.

| Model | Unrestricted | Common words | Readable English |
|---|---:|---:|---:|
| [Pythia 14M](pythia-14m-results/README.md) | 87.588× | 73.131× | 1.590× |
| [Pythia 1B](pythia-1b-results/README.md) | 727.950× | 1137.529× | 2.021× |
| [Pythia 6.9B](pythia-6.9b-results/README.md) | 300.039× | 382.305× | 1.519× |
| [OLMo 1B](olmo-1b-results/README.md) | 1662.199× | 1662.199× | 3.333× |

## FineWeb window attribution

Nine windows from Holly S. Atkins’s 2011 dissertation contained ordinary prose mixed with garbled text. At a fixed checkpoint, they occupied **1.76%** of one batch and accounted for **35.9%** of its gradient along the full batch’s gradient direction. This attribution covers the entire windows. The [source record and recovery instructions](examples/modded_nanogpt_dna/README.md#locating-garbled-fineweb-text) identify the original text in FineWeb.

## Models and data

| Family | Preset | Checkpoint step | Original training corpus | Windows per batch | Input tokens per window | Scored targets per window |
|---|---|---:|---|---:|---:|---:|
| Pythia | `14m` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| Pythia | `1b` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| Pythia | `6.9b` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| OLMo | `olmo-1b` | 360,000 | Dolma / OLMo mix v1.5 | 2,048 | 2,048 | 2,047 |

Checkpoint commits are pinned in [models.py](models.py). Twenty original batches
are recovered per checkpoint: batch 0 is for search, batches 1–10 are held out
for measurement, and batches 11–19 supply token frequencies and English passages.
Pythia models share the published Pile ordering; OLMo uses its released Dolma
shard list and sampler. No baseline text is decoded, retokenized or repacked.

Pythia stores a lookahead token for each input window. OLMo passes the full
original window and omits its final logit from the loss, following its training
code. Payload percentages refer to **scored target positions** in both families.

## How sequences are found

Each search scores candidates at 5% replacement using the RMS of the whole batch gradient.

1. **Unrestricted:** mutate periodic patterns of 1, 2, 4, 8 or 16 tokens, excluding
   special, whitespace-only and invalid decoded tokens.
2. **Common words:** use the same pattern search within up to 1,024 empirically
   frequent word-like tokens from the model's own source batches.
3. **Readable English:** choose distinct corpus passages using gradient sketches,
   greedy subset selection and full-gradient scoring, then consider capitalization
   edits. No artificial phrase repetition is introduced. Readability is assessed
   by explicit heuristics.

Each model and search yields a separate sequence. Each replacement size uses a prefix of that sequence, up to 10% of the batch. The periodic patterns start over in each window. For English, larger replacements retain the passages selected at 5% and append unused passages. Results describe the best candidates found within the search budget.

[ALGORITHM.md](ALGORITHM.md) gives the equations, candidate construction,
filtering rules, sketch projections, greedy gains, mutation budgets and exact
full-gradient scoring procedure.

## Install and run

Use Python 3.11 and CUDA GPUs supporting BF16:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python download.py
for model in 14m 1b 6.9b olmo-1b; do
  torchrun --standalone --nproc_per_node=gpu search.py \
    --model "$model" --output "runs/$model/search"
  torchrun --standalone --nproc_per_node=gpu sensitivity.py \
    --model "$model" --payloads "runs/$model/search" \
    --output "runs/$model/sensitivity"
done
python report.py
```

The downloader prepares all four presets by default. Select any subset with
`--models 14m olmo-1b`. Use `--weights-only` or `--data-only` to prepare one stage.
`--nproc_per_node=gpu` uses visible GPUs; `CUDA_VISIBLE_DEVICES` selects a subset.
The default workflow produces **300 measurements per model**: three scenarios,
ten held-out batches and ten replacement sizes.

Downloads contain one weight format and tokenizer files, without optimizer
states. Pythia weights need about 16 GB in total and its twenty batches 84 MB;
OLMo weights need about 4.7 GB and its twenty batches 168 MB. Data are fetched
through HTTP byte ranges rather than downloading the full corpora. Caches are
reusable. The OLMo order-file URL is unavailable, so [olmo_data.py](olmo_data.py)
reconstructs the exact released PCG64 shuffle with seed 6198 in epoch 0, retaining
only the required indices. Reconstruction needs about 6 GB of temporary RAM.

The 6.9B workflow targets eight 80 GB GPUs and roughly 512 GB of host RAM; CPU
gradient-prefix caches use about 330 GB. Each GPU holds a model replica and a
full FP32 gradient buffer. Smaller models use less memory.

## Working with run outputs

Search saves decoded payloads, token IDs, candidate scores and provenance.
Sensitivity saves each completed background atomically and resumes with identical
settings. Search directories are immutable; use a new directory for another
search. `--batches` and `--percentages` on sensitivity.py select a smaller grid.

Reports contain absolute gradient RMS, mean cross-entropy loss, paired clean-batch
RMS ratios and input hashes in `all-results.csv` in each report directory, with summary tables and
plots. `sensitivity.png`/`.pdf` show gradient RMS ratios; `loss.png`/`.pdf` show
full-batch cross-entropy against payload size, with individual backgrounds and a
median curve. Loss plots include the clean-batch median and min–max range as
references. Each report includes decoded previews and the complete frozen 10% streams
in `payloads/SCENARIO.txt`; combined reports with several models use
`payloads/MODEL/SCENARIO.txt`. Smaller doses use token prefixes. Payload
manifests record token counts, hashes and periodic patterns. `report.py --runs
PATH --output PATH` selects a run collection and output directory; include one
configuration per model. Search outputs under `--runs` are found automatically;
use `--payloads SEARCH_DIRECTORY ...` for search directories elsewhere. Model and
tokenizer hashes, original data indices and search settings are recorded with
each run.

The saved token IDs in the search output define the exact inputs; re-encoding
decoded text can change token boundaries.

Arithmetic is BF16 for model weights/backward, FP32 for cross entropy and gradient
accumulation, and FP64 for squared norms. RMS includes every model parameter.
GPU reduction order, CUDA and library versions can affect numerical results.

## Other models

Use a Hugging Face repository and revision, or a local model directory:

```bash
python download.py --models org/model --revision REVISION --weights-only
torchrun --standalone --nproc_per_node=gpu search.py \
  --model org/model --revision REVISION --data ORIGINAL_BATCH_DIRECTORY \
  --output runs/my-model/search
torchrun --standalone --nproc_per_node=gpu sensitivity.py \
  --model org/model --revision REVISION --data ORIGINAL_BATCH_DIRECTORY \
  --payloads runs/my-model/search --output runs/my-model/sensitivity
```

Branches and tags are resolved to commits on download. A new checkpoint needs a
data provider that recovers **its exact original batches**, following
[olmo_data.py](olmo_data.py). Supply integer `.npy` arrays shaped
`[windows, targets+1]` and a manifest with `original_batches: true`, checkpoint
identity, tokenizer hash, original batch indices/order provenance and file hashes.
Checkpoint identity is a matching repository/commit or model-state hash.
Tuning, background and source splits must be disjoint. [data.py](data.py) checks
these records; `models.tokenizer_hash()` supplies the tokenizer hash. The bundled
providers produce the manifests automatically.

The manifest's `input_mode` is `lookahead` (input `row[:-1]`, targets `row[1:]`)
or `full-window` (input the whole row, targets `row[1:]`, discard the last logit).
Dense, unpadded next-token batches are required. Batch dimensions come from the
original arrays. English search needs at least one full payload window at 5%,
120 qualifying source passages, and enough distinct passages to reach 10%.

GPT-NeoX, GPT-2, Llama, OLMo, Qwen, Mistral and OPT decoder layouts are recognized
when supported by the pinned Transformers version. Use `--blocks-path PATH` for
another layout or `--attention eager` without SDPA; use the same settings for
search and sensitivity. Tokenizers must define EOS. Custom loading belongs in
models.py and original-batch recovery in a data provider. Encoder-decoder and
quantized models are outside scope.

## Files

- models.py: checkpoint/tokenizer loading and decoder-block discovery.
- data.py: original-batch manifests, injection layout and HTTP byte ranges.
- olmo_data.py: original OLMo batch recovery.
- core.py: shared gradient accumulation and distributed reductions.
- english.py: passage filters, sketches and subset selection.
- download.py, search.py, sensitivity.py, report.py: workflow commands.

Sources: [Pythia](https://github.com/EleutherAI/pythia),
[tokenized Pile](https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled),
[OLMo](https://github.com/allenai/OLMo/tree/a737306e1b7162355fc8eea38c1138d566178cfb),
[OLMo training configuration](https://github.com/allenai/OLMo/blob/a737306e1b7162355fc8eea38c1138d566178cfb/configs/official/OLMo-1B.yaml).
Model weights, token arrays and intermediate run directories are excluded from
the release.

## License

Copyright (c) 2026 Francesco Orabona. Code is released under the
[MIT License](LICENSE). Downloaded models, datasets and dependencies retain their
own licenses.
