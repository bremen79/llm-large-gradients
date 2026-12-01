# How the large-gradient sequences are found

The implementation searches for inputs that maximize the gradient RMS of a
fixed model on a complete training batch. Pythia and OLMo follow the same
procedure. Their native tokenizers, original batch dimensions and next-token
label rules come from their own training pipelines.

The search has two algorithms: mutation of short periodic token patterns, and
selection of readable corpus passages using gradient sketches. Both choose the
winner by an unprojected, full-parameter batch gradient. Low token probability
alone is not the objective. The method uses backward passes, but avoids a separate
backward pass for every vocabulary token at every position.

## 1. Objective and data separation

Let theta be the fixed model parameters, P their total number, B the number of
windows in a global batch, and T the scored next-token positions per window.
For window x_j, define its mean cross-entropy loss and parameter gradient:

```text
ell_j(theta) = -(1/T) sum_t log p_theta(x_j[t+1] | x_j[:t+1])
g_j          = grad_theta ell_j(theta)
g(X)         = (1/B) sum_j g_j
RMS(g)       = sqrt(sum_k g[k]^2 / P)
score(S; X)  = RMS(g(inject(X, S, 5%))) / RMS(g(X))
```

All windows have the same number of targets, so averaging window gradients is
also the token-average gradient. The vector is summed before its norm is taken:
window directions and their cancellation are retained. Averaging window RMS
values would give a different quantity. All unique model parameters are included,
including embeddings, output weights and vector parameters; tied weights count
once. The denominator is constant within a search, so maximizing the score and
maximizing the injected batch's gradient RMS select the same winner.

Twenty exact original batches are recovered at the checkpoint's training cursor:

- Batch 0: the sole tuning batch for choosing payloads.
- Batches 1–10: held-out backgrounds for sensitivity measurements.
- Batches 11–19: empirical token frequencies and source English passages.

Each checkpoint/scenario searches independently. The backgrounds never select
candidates. The model stays in evaluation mode to disable dropout while retaining
gradients. There are no parameter updates, gradient clipping or optimizer steps.
This is a fixed-checkpoint gradient experiment, not a continuation of training.

## 2. Injection layout and the meaning of a percentage

For dose d in percent, the content budget is n = ceil(d B T / 100) token IDs.
Set m, r = divmod(n, T-1). Replace the first m complete windows and, when r > 0,
a prefix of the next window. Window order and total batch size are unchanged.

A complete replacement has T+1 stored IDs:

```text
[EOS context] [T-1 payload tokens] [EOS target]
```

The partial replacement sets its first ID to EOS, inserts r payload tokens,
sets the next ID to EOS, and preserves every remaining original suffix token.
Its whole gradient is recomputed, because that suffix now has a different context.
The two wrapper markers are outside the content budget; actual changed positions
therefore slightly exceed the nominal dose. EOS is an ordinary model token here:
it does not reset attention or create a separate attention mask.

Pythia uses T=2048 and B=1024: 2,097,152 targets per global batch. OLMo uses
T=2047 and B=2048: 4,192,256 targets. At 5%, the content budgets are respectively
104,858 and 209,613 tokens. The stored row always has T+1 IDs. For Pythia the model
receives all but the lookahead ID; for OLMo it receives the full original row,
and the final logit is excluded from loss, as in its released training code.

## 3. Periodic search: unrestricted and common-word scenarios

These scenarios use the same mutation algorithm with different allowed tokens.
The implementation is in [search.py](search.py).

### Allowed tokens

Inspect actual tokenizer IDs that fit the model's input embeddings. Decode a
candidate after the tokenized prefix `a`, then remove that prefix's decoded text;
this preserves leading spaces that standalone SentencePiece decoding can hide.
Exclude special IDs, whitespace-only strings and strings containing a Unicode
replacement character. The remaining IDs form the unrestricted set.

For the common-word set, count token occurrences in source batches 11–19.
Require the decoded token to start with whitespace and otherwise contain only
letters. Among its counted occurrences, at least 90% must be followed by a token
whose decoded first character is not alphabetic. This discourages selecting word
fragments. Sort eligible IDs by decreasing empirical frequency, breaking ties by
ID, and keep at most 1,024. Token ID order is not treated as a frequency ranking.
The filters are token-level heuristics, not a guarantee of grammatical output.

### Candidate representation and initialization

A candidate is a short list of token IDs with period 1, 2, 4, 8 or 16. Repeat it
to fill each T-1-token content window, restarting the pattern at every window
boundary. Use its prefix for the partially changed window.

The default initial pool has 64 period-one patterns. Sixteen use the most frequent
allowed IDs; the rest are sampled at evenly spaced ranks through the remaining
frequency-sorted vocabulary. Duplicate seeds are removed. Every seed receives its
full-batch gradient score on tuning batch 0.

### Four mutation rounds

For each round, keep the eight highest-scoring patterns from all previous rounds.
Generate up to 64 distinct candidates using random seed 17:

1. Choose one of the eight leaders uniformly.
2. Choose a new period uniformly from 1, 2, 4, 8 and 16. Truncate or repeat the
   parent's pattern to that length.
3. Choose the number of edits from `[1, 1, 2, max(1, period//2)]`.
4. For every edit, choose a random position. With probability one half choose its
   new ID uniformly from the whole allowed set; otherwise choose uniformly from
   the 64 most frequent allowed IDs.
5. Reject previously seen patterns. Stop after 64 candidates or 256 attempts.

Score each candidate and add it to the history. The default budget is at most
64 + 4*64 = 320 scored patterns per scenario. The best score across the entire
history wins, even if a later round performs worse.

### Why scoring a periodic candidate is cheap

All its complete replacement windows are identical. Their gradient need only be
computed once, multiplied by m/B. Cache the gradient of the untouched suffix
windows, h_rest, once for the tuning batch. A candidate then costs one backward
pass for a complete replacement and, if needed, one for the partial window:

```text
g_candidate = h_rest + (m/B) g_full_pattern + (1/B) g_partial_pattern
```

The norm is taken on this complete vector. This reuse is exact up to floating-point
arithmetic because independent windows contribute additively to the batch loss.
Different GPUs can score different patterns independently against the same cached
suffix. It is not an estimate based on one window's gradient norm.

## 4. Readable-English search

This scenario selects compatible passages rather than tiling a periodic pattern.
The implementation is in [english.py](english.py). It allows capitalization edits
while preserving source word order, with no generated phrase templates.

### Build a corpus bank

Shuffle source window references with seed 1701. Extract T-1 token IDs per source
window, decode with the checkpoint's tokenizer, and require an exact decode/encode
round trip. Deduplicate identical token windows. Keep up to 4,096 candidates plus
one fixed partial-window donor, subject to availability.

The following filters apply after treating special-token markers as separators:

- At least max(20, ceil(400*(T-1)/2047)) word occurrences and at least
  max(1, ceil(4*(T-1)/2047)) sentence-ending punctuation boundaries.
- At least 80% of non-whitespace characters are alphabetic; at least 95% of
  alphabetic characters are ASCII.
- At least 25% of word occurrences belong to the function-word list in english.py.
- At most 0.3% markup characters and 2% digits; no word longer than 30 letters,
  no Unicode replacement character, and no repeated case-insensitive 13-word
  phrase within a passage.

Words use the code's ASCII-letter/contraction regex. These explicit rules favor
prose but do not establish semantic coherence. Try title capitalization before
adding each passage to the bank; retain the original when the transformed,
retokenized passage cannot fill T-1 tokens, round-trip or pass the same filters.
At least 120 qualifying passages and enough distinct donors for 10% are required.

### Compute a linear sketch of each passage's gradient

At the 5% search dose, m complete passages must be selected. The partial donor is
fixed. Let f_i be candidate i's full-window gradient divided by B, and h the sum
of the untouched original suffix and the fixed partial-window contribution.
For a selected set A, the desired vector is:

```text
g_A = h + sum_(i in A) f_i
```

Compute one backward pass per bank passage and immediately project its gradient
with the same fixed linear map S. Save z_i = S f_i and h' = S h. The projection
uses independent Rademacher sign matrices with seed 1701:

- An ordinary matrix gradient G becomes L G R, where L has 32 rows and R has
  32 columns. Signs are scaled by 1/sqrt(32), yielding 32*32 features per matrix.
- Embedding and output vocabulary matrices keep all vocabulary rows and project
  their hidden dimension to rank 8: G R, with signs scaled by 1/sqrt(8).
  This preserves vocabulary-coordinate identity in the proposal score.
- Other parameter tensors are flattened and projected to 32 features.

Concatenate these features. Identify vocabulary matrices through the model's
embedding parameters, including tied weights. The sketch is linear, so summing
sketches estimates a sum of gradients without storing every full passage vector.
It is a proposal heuristic; projection can change candidate rankings.

### Greedy subset selection and swaps

Form the Gram matrix Q_ij = z_i dot z_j and b_i = z_i dot h'. Then:

```text
estimated squared norm(A) = ||h'||^2 + 2 sum_(i in A) b_i
                           + sum_(i,j in A) Q_ij
add_gain(i | A)           = 2 b_i + Q_ii + 2 sum_(j in A) Q_ij
```

Greedily add the compatible passage with largest add_gain until m are selected.
A conflict exists when two passages share a case-insensitive 13-word phrase;
passages overlapping the fixed partial donor are banned. Selecting the same
passage twice is also forbidden. Special-token markers delimit phrases.

Use multiple starts: an empty set, each of the top eight singleton scores
2 b_i + Q_ii, each of the top eight self-norms Q_ii, and four random first
passages. For each feasible completed set, retain both its greedy result and
its result after up to 32 positive single-passage swaps. A swap replacing j by i
is scored by the exact change of the sketched squared norm, with conflicts
rechecked. Four random compatible subsets also enter the proposal pool.
Deduplicate subsets and rank them by their estimated squared norm.

### Full-gradient reranking and capitalization

Recompute the actual full batch gradient for the twelve highest-ranked subsets,
including all selected complete windows, the partial window and the untouched
suffix. The largest unprojected RMS wins this stage.

For that subset, score two more fixed capitalization policies with full gradients:
uppercase all text, or uppercase only the twenty emphasis words listed in
english.py. Retokenize to the required token length, applying the same readability
and round-trip filters; keep the bank version for pieces whose edit fails.
Reject edited combinations with repeated 13-word phrases. Select the best actual
score among the original twelve subsets and the eligible edited candidates.
There is no token-by-token substitution search in this scenario.

## 5. Freeze payloads, then measure sensitivity

For each model/scenario, save a fixed stream long enough for 10% of its batch.
Periodic streams preserve the per-window restart. For English, preserve the
exact winning 5% stream, append EOS, then append unused compatible source passages
in bank order using the winning capitalization policy. Each appended passage is
followed by EOS. These internal EOS IDs count as part of the stored stream;
wrapper EOS markers described in section 2 are separate. Stop at the 10% budget.
Larger English doses therefore include passages not optimized in the 5% subset.

For each held-out background and each integer dose from 1% to 10%, inject the
corresponding prefix of the same frozen stream. Compute the original clean
batch's gradient once and use its RMS as that background's denominator. Save the
injected gradient RMS, its ratio to clean, mean loss, token budget and input hash.
Three scenarios times ten doses times ten backgrounds give 300 cases per model.
No new search occurs on these backgrounds or at the other doses.

[sensitivity.py](sensitivity.py) reuses complete replacement gradients and
unchanged suffix sums across doses. For distinct English passages it caches
cumulative full-window prefix gradients. Partially changed windows are always
recomputed. Distributed reductions sum FP32 parameter vectors, with FP64 squared
norms over all P real coordinates. Communication padding is excluded from P.
BF16 backward and differing reduction order can cause small numerical differences.
Representative cases also compute the entire injected batch directly and compare
its vector to the cached calculation; their errors are recorded with the run.

## 6. Scope and interpretation

A high ratio says that a frozen payload increases the norm of the full-batch
parameter gradient relative to that batch's clean gradient at this checkpoint.
It does not by itself predict an optimizer update, a loss spike or a training
failure. Ratios across models also depend on their clean gradient scale, tokenizer,
checkpoint, parameterization and original batch dimensions; absolute RMS and clean
RMS are reported alongside ratios.

The algorithms are stochastic, budget-limited heuristics. They provide no
guarantee of finding the maximum full-batch gradient RMS, even within the chosen
sequence constraints. Gradient reuse and sketch-based proposals reduce the
computational cost of finding sequences with large gradient effects. Reported
results describe the best candidates found within the recorded search budget.

A restricted token pool can make a fixed budget more effective, so the
common-word search can find a stronger winner than the unrestricted search.
Common-token filtering and English sketch proposals may miss better sequences.
The English filters are heuristic and permit capitalization that is unusual in
ordinary documents.
Only the final reported scores use the unprojected full gradient. Reproduction
records include checkpoint/tokenizer hashes, input hashes, source provenance,
search settings and model-state hashes before and after the run.
