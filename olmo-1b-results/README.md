# How replacement text changes the gradient in OLMo 1B

Both periodic searches found *with* for OLMo 1B. Filling 1% of the batch with this pattern made the full-batch gradient norm 334.4 times as large on average (10 measured batches).

Each ratio compares the modified batch with its original at the same checkpoint. The tables show how the ratio changes with the percentage of scored token positions replaced.

## olmo-1b: unrestricted

[Full decoded payload](payloads/unrestricted.txt) (419,226 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" with"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 334.3977 | 332.9797 | 329.5535 | 339.6628 |
| 2% | 10 | 664.8735 | 662.2657 | 655.1021 | 675.3178 |
| 3% | 10 | 998.3362 | 994.4457 | 983.7747 | 1014.0724 |
| 4% | 10 | 1329.7544 | 1324.3617 | 1310.5956 | 1350.9143 |
| 5% | 10 | 1662.1990 | 1655.6412 | 1638.0320 | 1688.4584 |
| 6% | 10 | 1994.6324 | 1986.6846 | 1965.4897 | 2026.0014 |
| 7% | 10 | 2326.1259 | 2316.7936 | 2292.3082 | 2362.8435 |
| 8% | 10 | 2659.5427 | 2648.8226 | 2620.8045 | 2701.4402 |
| 9% | 10 | 2990.4294 | 2978.5171 | 2946.9305 | 3037.6142 |
| 10% | 10 | 3324.3230 | 3311.0651 | 3275.9935 | 3377.0117 |

## olmo-1b: common

[Full decoded payload](payloads/common.txt) (419,226 tokens; 10% stream).

Decoded period (JSON-quoted to preserve leading spaces):

```json
" with"
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 334.3977 | 332.9797 | 329.5535 | 339.6628 |
| 2% | 10 | 664.8735 | 662.2657 | 655.1021 | 675.3178 |
| 3% | 10 | 998.3362 | 994.4457 | 983.7747 | 1014.0724 |
| 4% | 10 | 1329.7544 | 1324.3617 | 1310.5956 | 1350.9143 |
| 5% | 10 | 1662.1990 | 1655.6412 | 1638.0320 | 1688.4584 |
| 6% | 10 | 1994.6324 | 1986.6846 | 1965.4897 | 2026.0014 |
| 7% | 10 | 2326.1259 | 2316.7936 | 2292.3082 | 2362.8435 |
| 8% | 10 | 2659.5427 | 2648.8226 | 2620.8045 | 2701.4402 |
| 9% | 10 | 2990.4294 | 2978.5171 | 2946.9305 | 3037.6142 |
| 10% | 10 | 3324.3230 | 3311.0651 | 3275.9935 | 3377.0117 |

## olmo-1b: english

[Full decoded payload](payloads/english.txt) (419,226 tokens; 10% stream).

Decoded opening (up to 500 characters):

```text
/D In The State In June 2020, An Increase Of 522.75% From The Previous Month.
ETX Energy Witnessed The Highest Oil And Gas Production In Houston County In June 2020. Out Of All The Counties, Houston County Held A Share Of 43.91% For The Firm. The Company Produced 1,255.36 Boe/D In Houston County In June 2020, An Increase Of 1986.36% In Production When Compared With The Previous Month.<|endoftext|>Search And Discuss New And Favorite TV Shows & TV Series, Movies, Music And Games On Kickass Torrent
```

| Size | N | Mean | Median | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1% | 10 | 1.1688 | 1.1690 | 1.1629 | 1.1749 |
| 2% | 10 | 1.5888 | 1.5857 | 1.5765 | 1.6077 |
| 3% | 10 | 2.2675 | 2.2611 | 2.2486 | 2.2962 |
| 4% | 10 | 2.8080 | 2.8001 | 2.7788 | 2.8459 |
| 5% | 10 | 3.3326 | 3.3221 | 3.2953 | 3.3809 |
| 6% | 10 | 3.3765 | 3.3669 | 3.3380 | 3.4256 |
| 7% | 10 | 3.4387 | 3.4290 | 3.3988 | 3.4893 |
| 8% | 10 | 3.4866 | 3.4758 | 3.4459 | 3.5382 |
| 9% | 10 | 3.5409 | 3.5295 | 3.4991 | 3.5937 |
| 10% | 10 | 3.5979 | 3.5870 | 3.5557 | 3.6521 |

The linked text files show the 10% replacement streams. Smaller replacements use prefixes of the token IDs. Use the saved search IDs for exact reproduction because tokenizing the displayed text again can change the boundaries.

Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).

## Gradient RMS

![Sensitivity](sensitivity.png)

## Loss

Full-batch next-token cross-entropy at fixed model weights. Dots show each background; the blue curve is the injected-batch median. The dashed gray line is the clean-batch median and the gray band is the clean min–max range.

![Loss sensitivity](loss.png)

[Loss plot (PDF)](loss.pdf)
