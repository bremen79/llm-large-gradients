# How replacement text changes the gradient in Pythia 6.9B

The common-word search found *systems that* for Pythia 6.9B. Filling 1% of the batch with this pattern made the full-batch gradient norm 75.0 times as large on average (10 measured batches).

Each ratio compares the modified batch with its original at the same checkpoint. The tables show how the ratio changes with the percentage of scored token positions replaced.

## 6.9b: unrestricted

[Full decoded payload](payloads/unrestricted.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
"astern discussion"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 58.8770 | 59.0331 | 55.3140 | 61.7996 |
| 2% | 10 | 118.8937 | 119.2214 | 111.8136 | 124.8555 |
| 3% | 10 | 180.0096 | 180.6438 | 169.0306 | 188.8662 |
| 4% | 10 | 240.8658 | 241.4447 | 226.4520 | 252.8869 |
| 5% | 10 | 300.0393 | 300.8922 | 281.9157 | 315.0429 |
| 6% | 10 | 359.9235 | 360.9404 | 338.3622 | 377.9472 |
| 7% | 10 | 421.0020 | 422.1233 | 395.6446 | 441.9570 |
| 8% | 10 | 481.9084 | 483.2570 | 452.9907 | 505.9039 |
| 9% | 10 | 541.1827 | 542.7570 | 508.5237 | 568.2681 |
| 10% | 10 | 600.7467 | 602.5102 | 564.4404 | 630.8819 |

## 6.9b: common

[Full decoded payload](payloads/common.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" systems that"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 74.9590 | 75.1762 | 70.4226 | 78.7200 |
| 2% | 10 | 151.6206 | 152.0614 | 142.4617 | 159.2343 |
| 3% | 10 | 230.6659 | 231.3978 | 216.6151 | 242.2597 |
| 4% | 10 | 307.3652 | 308.2474 | 288.8397 | 322.7791 |
| 5% | 10 | 382.3048 | 383.4295 | 359.2255 | 401.4529 |
| 6% | 10 | 458.6156 | 459.9353 | 430.9534 | 481.5813 |
| 7% | 10 | 537.7019 | 539.2406 | 505.2724 | 564.5949 |
| 8% | 10 | 614.7013 | 616.4715 | 577.5956 | 645.5411 |
| 9% | 10 | 689.6481 | 691.6783 | 648.0170 | 724.1883 |
| 10% | 10 | 765.6388 | 767.9726 | 719.3186 | 803.9773 |

## 6.9b: english

[Full decoded payload](payloads/english.txt) (209,716 tokens; 10% stream).

Decoded opening (up to 500 characters):

```text
Pop Quizzes From THE Boss, Justifying Your Actions, Proving You're Doing Your
Job Right, Doing Postmortems, AND Looking Backwards. THE Offense Plays ARE All
About Creating Stuff AND Driving Things THAT Happen, While THE Defense Plays
ARE Always About Responding TO Things THAT Happen AND Anticipating So YOU Can
Respond Better.

THE Worst Jobs I Have Had Were Nothing But Running Defense Day IN AND Day Out.
Putting Out Fire After Fire, WITH Management Who Evidently Hired Me TO Put Out
Fires Yet Don
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 1.0331 | 1.0330 | 1.0283 | 1.0381 |
| 2% | 10 | 1.1136 | 1.1154 | 1.0992 | 1.1224 |
| 3% | 10 | 1.2223 | 1.2262 | 1.1956 | 1.2408 |
| 4% | 10 | 1.3632 | 1.3682 | 1.3229 | 1.3921 |
| 5% | 10 | 1.5193 | 1.5263 | 1.4639 | 1.5584 |
| 6% | 10 | 1.7103 | 1.7181 | 1.6382 | 1.7620 |
| 7% | 10 | 1.9608 | 1.9700 | 1.8699 | 2.0294 |
| 8% | 10 | 2.1739 | 2.1843 | 2.0676 | 2.2552 |
| 9% | 10 | 2.3941 | 2.4050 | 2.2713 | 2.4887 |
| 10% | 10 | 2.6311 | 2.6425 | 2.4905 | 2.7408 |

The linked text files show the 10% replacement streams. Smaller replacements use prefixes of the token IDs. Use the saved search IDs for exact reproduction because tokenizing the displayed text again can change the boundaries.

Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).

## Gradient RMS

![Sensitivity](sensitivity.png)

## Loss

Full-batch next-token cross-entropy at fixed model weights. Dots show each background; the blue curve is the injected-batch median. The dashed gray line is the clean-batch median and the gray band is the clean min–max range.

![Loss sensitivity](loss.png)

[Loss plot (PDF)](loss.pdf)
