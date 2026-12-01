# Large-Gradient Generation for LLMs

*Constructing token sequences that produce large gradients in language models.*

**Author:** Francesco Orabona

This exploration started with a **DNA passage in FineWeb**.
In a modded-nanogpt training run, the batch containing it produced a larger
gradient and a small, temporary validation-loss bump. A from-scratch reproduction
found a **2.80× full-batch gradient RMS** compared with replacing the 26
DNA-associated windows with ordinary text from the same batch. Those windows
occupy **5.08% of the global batch**, yet they manage to increase by more
than two times the RMS of the gradient of the batch! This motivated the
broader exploration of gradient RMS ratios below.

![Full-batch gradient RMS and loss during modded-nanogpt training](examples/modded_nanogpt_dna/results/training.png)

The figure records full-batch gradient RMS **before every optimizer update**
(top, logarithmic scale) and training loss (bottom). The blue curve is the shared
2,506-update training prefix. RMS generally decreases during training, then the
DNA batch produces the orange spike at update **2,507**. The green continuation
replaces its DNA-associated windows; both continuations then use the same
nineteen following batches. The **2.80×** ratio compares the DNA and replacement
batches at the same model state. The
[recorded results](examples/modded_nanogpt_dna/README.md#recorded-results) include a
close-up of the gradient spike and validation-loss bump.

The [DNA example](examples/modded_nanogpt_dna/README.md) contains the reproduction
scripts, numerical results and original DNA text.

After reafing about it, I found out that gradient spikes are a documented challenge
in LLM training, but their causes and dependence on particular training sequences
remain not completely understood.
So, I decided to investigate how much a small change to the contents of a
training batch can change its gradient.

Here, I show that replacing only a small fraction of a batch can produce
**very large increases in the full global-batch gradient
RMS**. With common-word periodic patterns and a nominal **1% payload**, mean RMS
ratios across ten backgrounds are **223× for Pythia 1B** and **334× for OLMo 1B**
relative to the corresponding original batches. At 5%, these means reach 1,138×
and 1,662×. These largest effects come from periodic patterns (like the DNA text);
readable English passages produce smaller increases. See
[the injection layout](ALGORITHM.md#2-injection-layout-and-the-meaning-of-a-percentage)
for the details.
Interestingly, loss changes are much smaller than the gradient RMS ratios. So, loss magnitude
alone does not predict gradient norm.

I find sequences on one training batch, freeze them, and measure their effect on
the **complete global-batch gradient** across ten other batches at payload sizes
of 1%, 2%, …, 10%. Pythia and OLMo use the same search and measurement algorithms,
each with its own checkpoint, tokenizer and exact original training batches.
In the Pythia/OLMo pipeline, weights stay fixed; no optimizer updates or training
checkpoints are produced.
These are constructed gradient spikes at fixed checkpoints; their consequences
for loss and training stability depend on the optimizer.

The search algorithms are **efficient heuristics for finding sequences that
produce large gradient changes**. They are not guaranteed to find the maximal
change, even within a scenario's constraints. Their purpose is to construct
disruptive sequences for controlled gradient experiments within a practical
compute budget.

## Models and data

| Family | Preset | Checkpoint step | Original training corpus | Windows per batch | Input tokens per window | Scored targets per window |
|---|---|---:|---|---:|---:|---:|
| Pythia | `14m` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| Pythia | `1b` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| Pythia | `6.9b` | 72,000 | Pile | 1,024 | 2,048 | 2,048 |
| OLMo | `olmo-1b` | 360,000 | Dolma / OLMo mix v1.5 | 2,048 | 2,048 | 2,047 |

Checkpoint commits are pinned in [models.py](models.py). Twenty original batches
are recovered per checkpoint: batch 0 is for search, batches 1–10 are backgrounds
for measurement, and batches 11–19 supply token frequencies and English passages.
Pythia models share the published Pile ordering; OLMo uses its released Dolma
shard list and sampler. No baseline text is decoded, retokenized or repacked.

Pythia stores a lookahead token for each input window. OLMo passes the full
original window and omits its final logit from the loss, following its training
code. Payload percentages refer to **scored target positions** in both families.

## How sequences are found

The objective is the RMS of the **whole batch's gradient**, including cancellation
between windows. Three independent searches run at a 5% payload size:

1. **Unrestricted:** mutate periodic patterns of 1, 2, 4, 8 or 16 tokens, excluding
   special, whitespace-only and invalid decoded tokens.
2. **Common words:** use the same pattern search within up to 1,024 empirically
   frequent word-like tokens from the model's own source batches.
3. **Readable English:** choose distinct corpus passages using gradient sketches,
   greedy subset selection and full-gradient scoring, then consider capitalization
   edits. No artificial phrase repetition is introduced. Readability is assessed
   by explicit heuristics.

Each model finds its own payload for each scenario. A frozen stream covers up
to 10% of a batch; smaller doses use prefixes. Periodic patterns restart in every
window. English preserves the winning 5% prefix and appends unused passages, so
its larger-dose curve also depends on those passages. Evaluation backgrounds do
not influence the search. The search is heuristic and has no optimality guarantee.

[ALGORITHM.md](ALGORITHM.md) gives the equations, candidate construction,
filtering rules, sketch projections, greedy gains, mutation budgets and exact
full-gradient scoring procedure.

## Results and outputs

Mean **5% full-batch RMS ratios** across ten backgrounds. Each linked report
contains all 300 measurements at 1–10% and their paired clean-batch values.

| Model | Unrestricted | Common words | Readable English |
|---|---:|---:|---:|
| [Pythia 14M](pythia-14m-results/README.md) | 87.588× | 73.131× | 1.590× |
| [Pythia 1B](pythia-1b-results/README.md) | 727.950× | 1137.529× | 2.021× |
| [Pythia 6.9B](pythia-6.9b-results/README.md) | 300.039× | 382.305× | 1.519× |
| [OLMo 1B](olmo-1b-results/README.md) | 1662.199× | 1662.199× | 3.333× |

Search saves decoded payloads, token IDs, candidate scores and provenance.
Sensitivity saves each completed background atomically and resumes with identical
settings. Search directories are immutable; use a new directory for another
search. `--batches` and `--percentages` on sensitivity.py select a smaller grid.

Reports contain absolute gradient RMS, mean cross-entropy loss, paired clean-batch
RMS ratios and input hashes in `results/all-results.csv`, with summary tables and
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
These measurements concern gradients; they do not measure subsequent loss spikes.

The [prediction-gradient analysis](examples/prediction_gradients/README.md)
examines why the Pythia 1B `season than` payload produces large gradients.
Within a payload window, its individual prediction gradients are both larger
and much more aligned than those in ten unmodified control windows. The analysis
also measures cancellation between all windows of the original full batches.

## Garbled text in FineWeb

Besides DNA, earlier gradient diagnostics identified **nine contributing
1,024-token windows** containing garbled dissertation text already present in
FineWeb. They are windows **199–207 of batch 2,328** (zero-based), in
`fineweb_train_000013.bin`, at shard token offsets **25,369,600–25,378,816**
(end exclusive). The verified source document is Holly S. Atkins's 2011
dissertation. PDF/font extraction damage is plausible; its exact cause has not
been established.

The [locator record](examples/modded_nanogpt_dna/fineweb-garbled-text.json)
contains the upstream document ID and URL, exact token and character ranges,
gradient attribution and checksums. Its historical Hugging Face row number no
longer identifies this document. The
[recovery script](examples/modded_nanogpt_dna/recover_garbled_text.py) downloads
only the original 1 MB batch and verifies the document and all nine windows:

```bash
python examples/modded_nanogpt_dna/recover_garbled_text.py
```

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
ten backgrounds and ten payload sizes.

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
