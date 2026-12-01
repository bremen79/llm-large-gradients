# How replacement text changes the gradient in Pythia 14M

The common-word search found *the the the the the more as the* for Pythia 14M. Filling 1% of the batch with this pattern made the full-batch gradient norm 14.7 times as large on average (10 measured batches).

Each ratio compares the modified batch with its original at the same checkpoint. The tables show how the ratio changes with the percentage of scored token positions replaced.

## 14m: unrestricted

[Full decoded payload](payloads/unrestricted.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" are vra.. are..."
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 17.5130 | 17.4000 | 17.1960 | 18.0179 |
| 2% | 10 | 35.0254 | 34.8668 | 34.3127 | 35.9942 |
| 3% | 10 | 52.5617 | 52.3480 | 51.4975 | 54.0102 |
| 4% | 10 | 70.0731 | 69.7797 | 68.6512 | 72.0121 |
| 5% | 10 | 87.5879 | 87.1951 | 85.8284 | 89.9943 |
| 6% | 10 | 105.0951 | 104.6372 | 102.9460 | 107.9619 |
| 7% | 10 | 122.6457 | 122.1369 | 120.1532 | 126.0445 |
| 8% | 10 | 140.1723 | 139.5894 | 137.3218 | 144.0313 |
| 9% | 10 | 157.6865 | 157.0171 | 154.4887 | 162.0470 |
| 10% | 10 | 175.1973 | 174.4746 | 171.6270 | 180.0133 |

## 14m: common

[Full decoded payload](payloads/common.txt) (209,716 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" the the the the the more as the"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 14.7037 | 14.6257 | 14.4041 | 15.1461 |
| 2% | 10 | 29.2994 | 29.2210 | 28.7134 | 29.9999 |
| 3% | 10 | 43.8841 | 43.6860 | 43.0105 | 45.0681 |
| 4% | 10 | 58.4819 | 58.2339 | 57.2857 | 60.1036 |
| 5% | 10 | 73.1309 | 72.8092 | 71.6683 | 75.1429 |
| 6% | 10 | 87.7621 | 87.3908 | 85.9802 | 90.1748 |
| 7% | 10 | 102.3698 | 101.9678 | 100.2995 | 105.2257 |
| 8% | 10 | 116.9590 | 116.4757 | 114.5806 | 120.1809 |
| 9% | 10 | 131.6066 | 131.0877 | 128.9296 | 135.2588 |
| 10% | 10 | 146.2279 | 145.6448 | 143.1642 | 150.2734 |

## 14m: english

[Full decoded payload](payloads/english.txt) (209,716 tokens; 10% stream).

Decoded opening (up to 500 characters):

```text
 Ensign. Amelia Turned So Pale At The Notion, That Mrs O'Dowd Stopped The Young Ensign In His Story. And It Was Captain Dobbin Who At The End Of The Day, Though Wounded Himself, Took Up The Lad In His Arms And Carried Him To The Surgeon, And Thence To The Cart Which Was To Bring Him Back To Brussels. And It Was He Who Promised The Driver Two Louis If He Would Make His Way To Mr Sedley's Hotel In The City; And Tell Mrs Captain Osborne That The Action Was Over, And That Her Husband Was Unhurt And
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 1.0357 | 1.0369 | 1.0303 | 1.0417 |
| 2% | 10 | 1.1165 | 1.1182 | 1.1070 | 1.1280 |
| 3% | 10 | 1.2401 | 1.2414 | 1.2270 | 1.2525 |
| 4% | 10 | 1.4095 | 1.4081 | 1.3917 | 1.4289 |
| 5% | 10 | 1.5899 | 1.5883 | 1.5675 | 1.6149 |
| 6% | 10 | 1.6395 | 1.6366 | 1.6133 | 1.6663 |
| 7% | 10 | 1.6765 | 1.6727 | 1.6498 | 1.7050 |
| 8% | 10 | 1.7076 | 1.7027 | 1.6793 | 1.7366 |
| 9% | 10 | 1.7374 | 1.7323 | 1.7084 | 1.7677 |
| 10% | 10 | 1.7656 | 1.7605 | 1.7379 | 1.7973 |

The linked text files show the 10% replacement streams. Smaller replacements use prefixes of the token IDs. Use the saved search IDs for exact reproduction because tokenizing the displayed text again can change the boundaries.

Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).

## Gradient RMS

![Sensitivity](sensitivity.png)

## Loss

Full-batch next-token cross-entropy at fixed model weights. Dots show each background; the blue curve is the injected-batch median. The dashed gray line is the clean-batch median and the gray band is the clean min–max range.

![Loss sensitivity](loss.png)

[Loss plot (PDF)](loss.pdf)
