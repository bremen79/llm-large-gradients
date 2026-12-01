# How replacement text changes the gradient in Pythia 1B

The common-word search found *season than* for Pythia 1B. Filling 1% of the batch with this pattern made the full-batch gradient norm 223.1 times as large on average (10 measured batches).

Each ratio compares the modified batch with its original at the same checkpoint. The tables show how the ratio changes with the percentage of scored token positions replaced.

## 1b: unrestricted

[Full decoded payload](payloads/unrestricted.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" with veget"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 142.7389 | 143.2916 | 136.7992 | 145.7823 |
| 2% | 10 | 285.4741 | 286.5785 | 273.5938 | 291.5613 |
| 3% | 10 | 431.7514 | 433.5974 | 413.7429 | 440.8386 |
| 4% | 10 | 585.1627 | 587.4127 | 560.7875 | 597.6304 |
| 5% | 10 | 727.9503 | 730.7608 | 697.6556 | 743.4759 |
| 6% | 10 | 870.6885 | 874.0500 | 834.4533 | 889.2591 |
| 7% | 10 | 1016.2479 | 1020.0807 | 974.0270 | 1037.8659 |
| 8% | 10 | 1170.2689 | 1174.7884 | 1121.5147 | 1195.1816 |
| 9% | 10 | 1313.1642 | 1318.2323 | 1258.5143 | 1341.1722 |
| 10% | 10 | 1455.8998 | 1461.5189 | 1395.3106 | 1486.9528 |

## 1b: common

[Full decoded payload](payloads/common.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" season than"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 223.1018 | 223.9653 | 213.8122 | 227.8864 |
| 2% | 10 | 448.0867 | 449.8101 | 429.6761 | 457.5934 |
| 3% | 10 | 679.0773 | 681.8065 | 650.8450 | 693.3597 |
| 4% | 10 | 913.5413 | 917.0778 | 875.4780 | 932.9818 |
| 5% | 10 | 1137.5286 | 1141.9172 | 1090.2016 | 1161.7867 |
| 6% | 10 | 1362.1215 | 1367.5076 | 1305.1310 | 1391.0920 |
| 7% | 10 | 1592.7912 | 1598.8892 | 1526.5469 | 1626.7557 |
| 8% | 10 | 1827.0790 | 1834.1758 | 1750.9933 | 1865.9758 |
| 9% | 10 | 2051.9583 | 2059.8774 | 1966.5517 | 2095.7233 |
| 10% | 10 | 2276.2724 | 2285.1107 | 2181.7374 | 2324.9765 |

## 1b: english

[Full decoded payload](payloads/english.txt) (209,716 tokens; 10% stream).

Decoded opening (up to 500 characters):

```text
 Four Decks, Including A Very Large Sun Deck THAT Can BE Flexibly Shaded FOR Sunbathing Or An Afternoon Nap.

THE Main Deck Office Has Recently Been Replaced WITH A 200-Bottle Wine Cellar Allowing Guests TO Enjoy A Large Variety OF Refined Wines. Armani’s Ideas AND Vision Have Leapt From Catwalk TO Cakewalk. Here IS THE Chance TO Charter THE Lifestyle.

MARIU IS Now An RYA Training Establishment FOR Personal Water Craft. AS Such, A Temporary License TO Drive Jet Skis AND Waverunners Can BE Award
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 1.0717 | 1.0727 | 1.0601 | 1.0777 |
| 2% | 10 | 1.2464 | 1.2488 | 1.2267 | 1.2611 |
| 3% | 10 | 1.4831 | 1.4894 | 1.4500 | 1.5022 |
| 4% | 10 | 1.7349 | 1.7450 | 1.6879 | 1.7595 |
| 5% | 10 | 2.0212 | 2.0337 | 1.9592 | 2.0503 |
| 6% | 10 | 2.2673 | 2.2813 | 2.1925 | 2.3022 |
| 7% | 10 | 2.5152 | 2.5299 | 2.4276 | 2.5535 |
| 8% | 10 | 2.8063 | 2.8222 | 2.7040 | 2.8512 |
| 9% | 10 | 3.0845 | 3.1017 | 2.9681 | 3.1347 |
| 10% | 10 | 3.3666 | 3.3842 | 3.2369 | 3.4235 |

The linked text files show the 10% replacement streams. Smaller replacements use prefixes of the token IDs. Use the saved search IDs for exact reproduction because tokenizing the displayed text again can change the boundaries.

Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).

## Gradient RMS

![Sensitivity](sensitivity.png)

## Loss

Full-batch next-token cross-entropy at fixed model weights. Dots show each background; the blue curve is the injected-batch median. The dashed gray line is the clean-batch median and the gray band is the clean min–max range.

![Loss sensitivity](loss.png)

[Loss plot (PDF)](loss.pdf)
