# Epoch-Aligned Adaptive Grid Resampling: Prototype Evaluation

Experimental evaluation across 19 synthetic industrial 1-day 1 Hz signals, asynchronous multi-rate variants,
and real public multi-channel datasets (UCI Hydraulic, Smartphone IMU, SKAB, UCI AirQuality).

## Experiment 1: Single-Series Rate-Distortion & Sibling Tax (19 Industrial 1-Day 1 Hz Signals)

### 1a. Matched-RMSE Point Counts (`<= prune` RMSE)

| Signal | prune k | prune RMSE | full_tree(i) | full_tree(l2) | sparse(i) | sparse(l2) | sparse_15m(i) | biased_b1(i) | biased_b2(i) | biased_b4(i) | biased_b2(l2) | uniform(i) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| temperature | 9685 | 0.03743 | 67405 (6.96x) | 67190 (6.94x) | 12979 (1.34x) | 9738 (1.01x) | 13007 (1.34x) | 13370 (1.38x) | 13439 (1.39x) | 13745 (1.42x) | 9700 (1.00x) | 86400 (8.92x) |
| flow | 11654 | 0.7835 | 57170 (4.91x) | 53429 (4.58x) | 15351 (1.32x) | 11269 (0.97x) | 15388 (1.32x) | 15863 (1.36x) | 16022 (1.37x) | 16257 (1.39x) | 11207 (0.96x) | 86400 (7.41x) |
| tank-level | 90 | 0.01765 | 15063 (167.37x) | 466 (5.18x) | 4833 (53.70x) | 82 (0.91x) | 4918 (54.64x) | 7558 (83.98x) | 7410 (82.33x) | 7058 (78.42x) | 109 (1.21x) | 86400 (960.00x) |
| valve | 55 | 3.415e-13 | 495 (9.00x) | 495 (9.00x) | 55 (1.00x) | 55 (1.00x) | 120 (2.18x) | 55 (1.00x) | 55 (1.00x) | 55 (1.00x) | 55 (1.00x) | 86400 (1570.91x) |
| ph-float32 | 12984 | 0.006433 | 70996 (5.47x) | 70527 (5.43x) | 16549 (1.27x) | 13021 (1.00x) | 16602 (1.28x) | 16436 (1.27x) | 16608 (1.28x) | 17048 (1.31x) | 12631 (0.97x) | 86400 (6.65x) |
| motor-current | 84 | 0.8247 | 19223 (228.85x) | 1998 (23.79x) | 7016 (83.52x) | 4584 (54.57x) | 7154 (85.17x) | 9525 (113.39x) | 9574 (113.98x) | 9260 (110.24x) | 4380 (52.14x) | 86400 (1028.57x) |
| totalizer | 14 | 0.02702 | 333 (23.79x) | 161 (11.50x) | 24 (1.71x) | 14 (1.00x) | 1175 (83.93x) | 1975 (141.07x) | 1960 (140.00x) | 3319 (237.07x) | 14 (1.00x) | 86400 (6171.43x) |
| batch | 423 | 0.04354 | 15672 (37.05x) | 729 (1.72x) | 5159 (12.20x) | 928 (2.19x) | 5230 (12.36x) | 7742 (18.30x) | 7435 (17.58x) | 7025 (16.61x) | 860 (2.03x) | 86400 (204.26x) |
| vibration | 494 | 0.02601 | 17097 (34.61x) | 10251 (20.75x) | 4226 (8.55x) | 678 (1.37x) | 4294 (8.69x) | 6146 (12.44x) | 6146 (12.44x) | 5592 (11.32x) | 1074 (2.17x) | 86400 (174.90x) |
| compressor | 760 | 0.08938 | 26972 (35.49x) | 26965 (35.48x) | 4077 (5.36x) | 561 (0.74x) | 4096 (5.39x) | 6785 (8.93x) | 6699 (8.81x) | 6313 (8.31x) | 617 (0.81x) | 86400 (113.68x) |
| white-noise | 8 | 0.8391 | 16103 (2012.88x) | 7 (0.88x) | 6312 (789.00x) | 4 (0.50x) | 6414 (801.75x) | 8747 (1093.38x) | 8738 (1092.25x) | 8291 (1036.38x) | 7 (0.88x) | 86400 (10800.00x) |
| sine | 3368 | 0.0009751 | 71199 (21.14x) | 70902 (21.05x) | 3882 (1.15x) | 2393 (0.71x) | 3870 (1.15x) | 3730 (1.11x) | 3697 (1.10x) | 3914 (1.16x) | 2426 (0.72x) | 5761 (1.71x) |
| furnace | 3664 | 0.0848 | 32037 (8.74x) | 31967 (8.72x) | 8795 (2.40x) | 3847 (1.05x) | 8827 (2.41x) | 10586 (2.89x) | 10571 (2.89x) | 10499 (2.87x) | 4069 (1.11x) | 86400 (23.58x) |
| furnace-dropout | 3626 | 0.08485 | 32127 (8.86x) | 32063 (8.84x) | 8773 (2.42x) | 3833 (1.06x) | 8797 (2.43x) | 10571 (2.92x) | 10552 (2.91x) | 10455 (2.88x) | 4052 (1.12x) | 86400 (23.83x) |
| grid-frequency | 15579 | 0.0009615 | 73067 (4.69x) | 72361 (4.64x) | 19237 (1.23x) | 15491 (0.99x) | 19289 (1.24x) | 18766 (1.20x) | 18975 (1.22x) | 19321 (1.24x) | 14924 (0.96x) | 86400 (5.55x) |
| ambient-C | 4717 | 0.04112 | 38992 (8.27x) | 38318 (8.12x) | 6325 (1.34x) | 4192 (0.89x) | 6378 (1.35x) | 6780 (1.44x) | 7187 (1.52x) | 7451 (1.58x) | 4377 (0.93x) | 86400 (18.32x) |
| ambient-K | 4714 | 0.04115 | 38992 (8.27x) | 38318 (8.13x) | 6326 (1.34x) | 4203 (0.89x) | 6369 (1.35x) | 6720 (1.43x) | 7122 (1.51x) | 7404 (1.57x) | 4309 (0.91x) | 86400 (18.33x) |
| level-quiet | 21 | 0.005838 | 10830 (515.71x) | 130 (6.19x) | 24 (1.14x) | 19 (0.90x) | 183 (8.71x) | 25 (1.19x) | 25 (1.19x) | 45 (2.14x) | 19 (0.90x) | 86400 (4114.29x) |
| pyrometer | 4929 | 1.762 | 27499 (5.58x) | 27491 (5.58x) | 7869 (1.60x) | 3699 (0.75x) | 7964 (1.62x) | 10223 (2.07x) | 10198 (2.07x) | 9871 (2.00x) | 4278 (0.87x) | 86400 (17.53x) |

### 1b. Summary Across 19 Signals (Ratio `k / k_prune` at Matched RMSE)

| Method | Median `k/k_prune` | Mean `k/k_prune` | Min | Max |
|---|---:|---:|---:|---:|
| prune | 1.00x | 1.00x | 1.00x | 1.00x |
| prune_refit | 1.00x | 1.00x | 1.00x | 1.00x |
| full_tree(interp) | 9.00x | 165.66x | 4.69x | 2012.88x |
| full_tree(l2) | 8.12x | 10.34x | 0.88x | 35.48x |
| sparse_tree(interp) | 1.60x | 51.14x | 1.00x | 789.00x |
| sparse_tree(l2) | 0.99x | 3.82x | 0.50x | 54.57x |
| sparse_anch15m(interp) | 2.41x | 56.75x | 1.15x | 801.75x |
| biased_b1(interp) | 2.07x | 78.46x | 1.00x | 1093.38x |
| biased_b2(interp) | 2.07x | 78.25x | 1.00x | 1092.25x |
| biased_b4(interp) | 2.14x | 79.94x | 1.00x | 1036.38x |
| biased_b2(l2) | 0.97x | 3.77x | 0.72x | 52.14x |
| uniform(interp) | 23.83x | 1329.99x | 1.71x | 10800.00x |

### 1c. Equal `error_per_point` (Default `0.5% / (n/10)`, `noise_floor=1.05`)

| Method | Median `k/k_prune` | Mean `k/k_prune` | Median `rmse/rmse_prune` | Mean `rmse/rmse_prune` (excl. exact-0 `valve`) |
|---|---:|---:|---:|---:|
| prune | 1.00x | 1.00x | 1.00x | 1.00x |
| full_tree(interp) | 7.05x | 12.62x | 1.26x | 5.99x |
| full_tree(l2) | 7.05x | 12.62x | 1.13x | 3.98x |
| sparse_tree(interp) | 2.49x | 3.01x | 1.20x | 3.50x |
| biased_b2(interp) | 1.01x | 3.64x | 1.17x | 1.17x |
| uniform(interp) | 17.53x | 227.52x | 1.10x | 1.97x |

## Experiment 2: Multi-Series Timestamp Overlap & `encode_tagged` Storage

### 2a. 19 Industrial Tags (1 Day, Synchronous 1 Hz) (M=19, raw samples=1,641,600)

| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 1,641,600 | 86,400 | 1.000 | 100.0% | 1.000 | 682,529 | 3.326 |
| prune | 76,869 | 50,084 | 0.081 | 38.7% | 0.022 | 117,442 | 0.572 |
| full_tree(i) | 631,272 | 86,386 | 0.385 | 99.9% | 0.203 | 407,164 | 1.984 |
| full_tree(l2) | 543,768 | 86,386 | 0.331 | 99.9% | 0.147 | 484,137 | 2.359 |
| sparse_tree(i) | 137,812 | 67,251 | 0.108 | 59.1% | 0.044 | 207,000 | 1.009 |
| sparse_tree(l2) | 78,611 | 49,918 | 0.083 | 40.0% | 0.026 | 176,209 | 0.859 |
| sparse_anch15m(i) | 140,075 | 67,341 | 0.109 | 59.4% | 0.054 | 210,001 | 1.023 |
| biased_b1(i) | 161,603 | 72,299 | 0.118 | 66.1% | 0.050 | 238,611 | 1.163 |
| biased_b2(i) | 162,413 | 69,127 | 0.124 | 64.2% | 0.064 | 242,262 | 1.181 |
| biased_b2(l2) | 79,108 | 47,629 | 0.087 | 41.2% | 0.032 | 175,949 | 0.857 |
| biased_b4(i) | 162,923 | 65,134 | 0.132 | 61.9% | 0.081 | 239,309 | 1.166 |
| uniform(i) | 1,560,961 | 86,400 | 0.951 | 100.0% | 0.902 | 681,022 | 3.319 |

### 2b. 19 Industrial Tags (1 Day, Async Multi-Rate Jittered 0.2/0.5/1 Hz) (M=19, raw samples=967,680)

| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 967,680 | 967,675 | 0.053 | 0.0% | 0.000 | 4,529,028 | 37.442 |
| prune | 172,412 | 172,407 | 0.053 | 0.0% | 0.000 | 1,007,245 | 8.327 |
| full_tree(i) | 864,871 | 170,095 | 0.268 | 80.2% | 0.187 | 1,227,154 | 10.145 |
| full_tree(l2) | 813,466 | 169,630 | 0.252 | 76.4% | 0.167 | 1,184,742 | 9.794 |
| sparse_tree(i) | 406,051 | 166,564 | 0.128 | 60.2% | 0.039 | 668,299 | 5.525 |
| sparse_tree(l2) | 381,013 | 166,156 | 0.121 | 57.7% | 0.031 | 619,859 | 5.124 |
| sparse_anch15m(i) | 407,222 | 166,562 | 0.129 | 60.2% | 0.053 | 672,800 | 5.562 |
| biased_b1(i) | 571,506 | 172,830 | 0.174 | 100.0% | 0.050 | 567,698 | 4.693 |
| biased_b2(i) | 572,942 | 172,830 | 0.174 | 100.0% | 0.060 | 575,957 | 4.762 |
| biased_b2(l2) | 539,770 | 172,830 | 0.164 | 100.0% | 0.042 | 507,720 | 4.197 |
| biased_b4(i) | 572,972 | 172,830 | 0.174 | 100.0% | 0.069 | 571,449 | 4.724 |
| uniform(i) | 1,221,121 | 172,830 | 0.372 | 100.0% | 0.391 | 826,361 | 6.832 |

### 2c. UCI Hydraulic (5 Channels, 100/10/1 Hz, 200 Cycles) (M=5, raw samples=2,544,000)

| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 2,544,000 | 1,200,000 | 0.424 | 100.0% | 0.244 | 1,147,663 | 3.609 |
| prune | 236,723 | 221,786 | 0.213 | 6.5% | 0.022 | 380,559 | 1.197 |
| full_tree(i) | 1,001,374 | 706,683 | 0.283 | 33.2% | 0.172 | 695,095 | 2.186 |
| full_tree(l2) | 998,913 | 705,971 | 0.283 | 33.1% | 0.171 | 1,123,102 | 3.532 |
| sparse_tree(i) | 931,105 | 697,638 | 0.267 | 30.6% | 0.056 | 640,974 | 2.016 |
| sparse_tree(l2) | 925,240 | 696,519 | 0.266 | 30.4% | 0.052 | 1,048,058 | 3.296 |
| sparse_anch15m(i) | 931,119 | 697,638 | 0.267 | 30.6% | 0.057 | 640,775 | 2.015 |
| biased_b1(i) | 308,992 | 285,401 | 0.217 | 7.9% | 0.026 | 467,824 | 1.471 |
| biased_b2(i) | 313,560 | 279,464 | 0.224 | 11.1% | 0.035 | 475,675 | 1.496 |
| biased_b2(l2) | 236,964 | 214,623 | 0.221 | 9.5% | 0.030 | 481,336 | 1.514 |
| biased_b4(i) | 320,603 | 276,942 | 0.232 | 13.9% | 0.044 | 485,786 | 1.528 |
| uniform(i) | 2,544,000 | 1,200,000 | 0.424 | 100.0% | 0.244 | 1,147,663 | 3.609 |

### 2d. Smartphone IMU (6 Channels, Real Jittered ~50 Hz) (M=6, raw samples=5,307)

| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 5,307 | 1,746 | 0.507 | 100.0% | 0.408 | 9,007 | 13.578 |
| prune | 2,627 | 1,460 | 0.300 | 59.2% | 0.154 | 6,737 | 10.156 |
| full_tree(i) | 9,571 | 1,974 | 0.808 | 100.0% | 0.740 | 14,601 | 22.010 |
| full_tree(l2) | 9,426 | 1,974 | 0.796 | 99.8% | 0.719 | 14,799 | 22.309 |
| sparse_tree(i) | 3,078 | 1,400 | 0.366 | 68.0% | 0.224 | 7,702 | 11.610 |
| sparse_tree(l2) | 2,556 | 1,288 | 0.331 | 60.3% | 0.186 | 6,749 | 10.174 |
| sparse_anch15m(i) | 3,078 | 1,400 | 0.366 | 68.0% | 0.224 | 7,702 | 11.610 |
| biased_b1(i) | 3,057 | 1,388 | 0.367 | 68.2% | 0.224 | 7,677 | 11.573 |
| biased_b2(i) | 3,117 | 1,394 | 0.373 | 67.8% | 0.237 | 7,750 | 11.683 |
| biased_b2(l2) | 2,556 | 1,265 | 0.337 | 60.9% | 0.198 | 6,775 | 10.213 |
| biased_b4(i) | 3,226 | 1,374 | 0.391 | 69.8% | 0.263 | 7,990 | 12.044 |
| uniform(i) | 10,314 | 1,974 | 0.871 | 100.0% | 0.845 | 14,824 | 22.346 |

### 2e. SKAB Industrial (7 Channels, 1 Hz) (M=7, raw samples=65,835)

| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 65,835 | 9,405 | 1.000 | 100.0% | 1.000 | 56,608 | 6.879 |
| prune | 14,359 | 8,701 | 0.236 | 58.7% | 0.054 | 24,687 | 3.000 |
| full_tree(i) | 36,038 | 9,957 | 0.517 | 98.2% | 0.304 | 41,714 | 5.069 |
| full_tree(l2) | 28,706 | 9,957 | 0.412 | 96.5% | 0.293 | 39,877 | 4.846 |
| sparse_tree(i) | 16,979 | 8,922 | 0.272 | 68.1% | 0.079 | 31,134 | 3.783 |
| sparse_tree(l2) | 13,935 | 8,570 | 0.232 | 56.2% | 0.134 | 29,601 | 3.597 |
| sparse_anch15m(i) | 17,027 | 8,922 | 0.273 | 68.2% | 0.084 | 31,201 | 3.791 |
| biased_b1(i) | 17,496 | 8,909 | 0.281 | 69.5% | 0.090 | 32,380 | 3.935 |
| biased_b2(i) | 17,472 | 8,872 | 0.281 | 69.0% | 0.094 | 32,376 | 3.934 |
| biased_b2(l2) | 13,644 | 8,462 | 0.230 | 54.6% | 0.075 | 29,267 | 3.556 |
| biased_b4(i) | 17,486 | 8,848 | 0.282 | 68.3% | 0.105 | 32,350 | 3.931 |
| uniform(i) | 69,727 | 9,961 | 1.000 | 100.0% | 1.000 | 43,563 | 5.294 |

## Experiment 3: Ladder Design Comparison

### 3. Async 19 Tags (0.2/0.5/1 Hz)

| Ladder | Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | `encode_tagged` B |
|---|---|---:|---:|---:|---:|---:|
| 1_5 (nested) | full_tree(i) | 864,871 | 170,095 | 0.268 | 80.2% | 1,227,154 |
| 1_5 (nested) | biased_b2(i) | 572,942 | 172,830 | 0.174 | 100.0% | 575,957 |
| 1_2 (nested) | full_tree(i) | 1,007,789 | 338,107 | 0.157 | 48.0% | 1,222,782 |
| 1_2 (nested) | biased_b2(i) | 289,636 | 140,737 | 0.108 | 50.0% | 562,141 |
| 10+macro (nested) | full_tree(i) | 1,054,598 | 448,339 | 0.124 | 30.1% | 1,109,527 |
| 10+macro (nested) | biased_b2(i) | 283,055 | 148,556 | 0.100 | 44.8% | 560,684 |
| 10_strict (nested) | full_tree(i) | 1,081,323 | 448,699 | 0.127 | 30.6% | 960,509 |
| 10_strict (nested) | biased_b2(i) | 282,006 | 148,858 | 0.100 | 44.6% | 558,265 |
| pow2 (nested) | full_tree(i) | 611,851 | 160,396 | 0.201 | 72.2% | 960,521 |
| pow2 (nested) | biased_b2(i) | 538,493 | 172,830 | 0.164 | 100.0% | 513,300 |
| 1_2_5 (NON-nested) | full_tree(i) | 864,871 | 170,095 | 0.268 | 80.2% | 1,227,154 |
| 1_2_5 (NON-nested) | biased_b2(i) | 572,942 | 172,830 | 0.174 | 100.0% | 575,957 |

### 3. UCI Hydraulic (100/10/1 Hz)

| Ladder | Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | `encode_tagged` B |
|---|---|---:|---:|---:|---:|---:|
| 1_5 (nested) | full_tree(i) | 1,001,374 | 706,683 | 0.283 | 33.2% | 695,095 |
| 1_5 (nested) | biased_b2(i) | 313,560 | 279,464 | 0.224 | 11.1% | 475,675 |
| 1_2 (nested) | full_tree(i) | 880,378 | 630,017 | 0.279 | 31.2% | 622,366 |
| 1_2 (nested) | biased_b2(i) | 316,580 | 282,313 | 0.224 | 11.1% | 477,910 |
| 10+macro (nested) | full_tree(i) | 1,204,731 | 830,605 | 0.290 | 39.1% | 648,097 |
| 10+macro (nested) | biased_b2(i) | 310,191 | 281,546 | 0.220 | 9.4% | 469,372 |
| 10_strict (nested) | full_tree(i) | 1,212,410 | 863,177 | 0.281 | 34.6% | 637,211 |
| 10_strict (nested) | biased_b2(i) | 310,075 | 281,599 | 0.220 | 9.4% | 469,360 |
| pow2 (nested) | full_tree(i) | 795,010 | 576,646 | 0.276 | 28.7% | 975,628 |
| pow2 (nested) | biased_b2(i) | 478,704 | 373,990 | 0.256 | 24.3% | 738,690 |
| 1_2_5 (NON-nested) | full_tree(i) | 793,259 | 565,827 | 0.280 | 29.9% | 688,813 |
| 1_2_5 (NON-nested) | biased_b2(i) | 321,280 | 280,789 | 0.229 | 12.9% | 485,432 |

### 3. Smartphone IMU (~50 Hz)

| Ladder | Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | `encode_tagged` B |
|---|---|---:|---:|---:|---:|---:|
| 1_5 (nested) | full_tree(i) | 9,571 | 1,974 | 0.808 | 100.0% | 14,601 |
| 1_5 (nested) | biased_b2(i) | 3,117 | 1,394 | 0.373 | 67.8% | 7,750 |
| 1_2 (nested) | full_tree(i) | 9,556 | 1,963 | 0.811 | 99.9% | 15,247 |
| 1_2 (nested) | biased_b2(i) | 3,149 | 1,406 | 0.373 | 67.1% | 7,814 |
| 10+macro (nested) | full_tree(i) | 9,675 | 1,974 | 0.817 | 100.0% | 14,472 |
| 10+macro (nested) | biased_b2(i) | 3,067 | 1,399 | 0.365 | 67.2% | 7,680 |
| 10_strict (nested) | full_tree(i) | 8,775 | 1,965 | 0.744 | 98.2% | 13,737 |
| 10_strict (nested) | biased_b2(i) | 3,067 | 1,399 | 0.365 | 67.2% | 7,680 |
| pow2 (nested) | full_tree(i) | 6,171 | 1,263 | 0.814 | 99.2% | 10,611 |
| pow2 (nested) | biased_b2(i) | 4,362 | 1,220 | 0.596 | 91.6% | 9,294 |
| 1_2_5 (NON-nested) | full_tree(i) | 8,972 | 1,966 | 0.761 | 99.5% | 14,987 |
| 1_2_5 (NON-nested) | biased_b2(i) | 3,218 | 1,384 | 0.388 | 69.4% | 7,953 |

## Experiment 4: Resampling Operators & Outliers (Feature vs. Bug)

### 4a. Phase-Dependent Outlier Lottery (`furnace` + 3s dropout to `0 °F`)

| Placement | Method | k | RMSE vs Clean | MaxErr vs Clean | RMSE vs Glitchy |
|---|---|---:|---:|---:|---:|
| on 4h tick (12:00:00) | prune (default) | 3617 | 11.718 | 2109.2 | 0.085 |
| on 4h tick (12:00:00) | full_tree(interp) | 30457 | 11.718 | 2109.2 | 0.144 |
| on 4h tick (12:00:00) | full_tree(hat_avg) | 30457 | 10.830 | 2109.2 | 1.698 |
| on 4h tick (12:00:00) | full_tree(l2_refit) | 30457 | 11.718 | 2109.2 | 0.132 |
| on 4h tick (12:00:00) | full_tree(huber_refit) | 30457 | 11.718 | 2109.2 | 0.133 |
| on 4h tick (12:00:00) | full_tree(interp, cap=500) | 499 | 11.729 | 2109.2 | 0.522 |
| on 4h tick (12:00:00) | full_tree(hat_avg, cap=500) | 499 | 10.843 | 2109.2 | 1.780 |
| on 4h tick (12:00:00) | full_tree(l2_refit, cap=500) | 499 | 11.727 | 2109.2 | 0.488 |
| on 4h tick (12:00:00) | full_tree(huber_refit, cap=500) | 499 | 11.728 | 2109.2 | 0.489 |
| on 4h tick (12:00:00) | prune(max_error=1) | 3617 | 11.718 | 2109.2 | 0.085 |
| on 4h tick (12:00:00) | full_tree(interp, max_error=1) | 4794 | 11.718 | 2109.2 | 0.105 |
| off coarse tick (12:00:07) | prune (default) | 3620 | 11.718 | 2109.2 | 0.085 |
| off coarse tick (12:00:07) | full_tree(interp) | 30443 | 11.718 | 2109.2 | 0.144 |
| off coarse tick (12:00:07) | full_tree(hat_avg) | 30443 | 10.830 | 2109.1 | 1.698 |
| off coarse tick (12:00:07) | full_tree(l2_refit) | 30443 | 11.718 | 2109.2 | 0.132 |
| off coarse tick (12:00:07) | full_tree(huber_refit) | 30443 | 11.718 | 2109.2 | 0.133 |
| off coarse tick (12:00:07) | full_tree(interp, cap=500) | 499 | 0.515 | 2.5 | 11.728 |
| off coarse tick (12:00:07) | full_tree(hat_avg, cap=500) | 499 | 1.389 | 33.6 | 11.595 |
| off coarse tick (12:00:07) | full_tree(l2_refit, cap=500) | 499 | 2.097 | 58.6 | 11.549 |
| off coarse tick (12:00:07) | full_tree(huber_refit, cap=500) | 499 | 0.482 | 2.2 | 11.728 |
| off coarse tick (12:00:07) | prune(max_error=1) | 3620 | 11.718 | 2109.2 | 0.085 |
| off coarse tick (12:00:07) | full_tree(interp, max_error=1) | 4788 | 11.718 | 2109.2 | 0.105 |

### 4b. Real Glitches: UCI AirQuality (`-200` Sensor Error Codes)

| Channel | Method | k | Glitches Kept (`val < -50`) | RMSE vs Clean (`x != -200`) | MaxErr vs Clean |
|---|---|---:|---:|---:|---:|
| CO(GT) | prune | 1850 | 229 | 0.344 | 2.10 |
| CO(GT) | full_tree(interp) | 4057 | 642 | 0.367 | 2.10 |
| CO(GT) | full_tree(hat_avg) | 4057 | 644 | 4.273 | 67.33 |
| CO(GT) | full_tree(l2_refit) | 4057 | 642 | 0.274 | 1.79 |
| CO(GT) | full_tree(huber_refit) | 4057 | 642 | 0.291 | 2.24 |
| CO(GT) | full_tree(interp, cap=400) | 2341 | 523 | 30.345 | 203.70 |
| CO(GT) | full_tree(l2_refit, cap=400) | 2341 | 548 | 12.560 | 146.01 |
| CO(GT) | full_tree(huber_refit, cap=400) | 2341 | 377 | 7.715 | 200.96 |
| T | prune | 2425 | 29 | 0.313 | 2.23 |
| T | full_tree(interp) | 4507 | 135 | 0.336 | 1.80 |
| T | full_tree(hat_avg) | 4507 | 136 | 1.337 | 74.23 |
| T | full_tree(l2_refit) | 4507 | 135 | 0.247 | 1.75 |
| T | full_tree(huber_refit) | 4507 | 135 | 0.256 | 1.99 |
| T | full_tree(interp, cap=400) | 2341 | 91 | 5.303 | 222.70 |
| T | full_tree(l2_refit, cap=400) | 2341 | 97 | 4.338 | 172.07 |
| T | full_tree(huber_refit, cap=400) | 2341 | 89 | 3.877 | 222.35 |

### 4c. Real Narrow Spikes vs. Noise Truth (`pyrometer`, 1-Day)

| Mode | Method | k | RMSE vs Noise-Free Truth | Peaks Captured (>=90% height) |
|---|---|---:|---:|---:|
| default (RMSE only) | prune | 4929 | 1.156 | 100.0% |
| default (RMSE only) | full_tree(interp) | 27491 | 1.671 | 99.6% |
| default (RMSE only) | full_tree(hat_avg) | 27491 | 3.015 | 99.1% |
| default (RMSE only) | full_tree(l2_refit) | 27491 | 1.305 | 99.6% |
| default (RMSE only) | full_tree(huber_refit) | 27491 | 1.471 | 99.6% |
| max_error=20.0 | prune | 4930 | 1.155 | 100.0% |
| max_error=20.0 | full_tree(interp) | 6700 | 1.530 | 100.0% |
| max_error=20.0 | full_tree(hat_avg) | 6700 | 2.778 | 99.6% |
| max_error=20.0 | full_tree(l2_refit) | 6700 | 0.633 | 100.0% |
| max_error=20.0 | full_tree(huber_refit) | 6700 | 0.637 | 100.0% |

### 4d. Noise Attenuation Against Underlying Truth (`white-noise`, `noisy-sine`)

| Signal | Method | k | RMSE vs Raw Scans | RMSE vs Noise-Free Truth |
|---|---|---|---|---|
| white-noise (σ=1) | prune | 8 | 0.8391 | 0.2141 |
| white-noise (σ=1) | prune(refit=True) | 8 | 0.8383 | 0.2114 |
| white-noise (σ=1) | full_tree(interp) | 24 | 1.0189 | 0.6090 |
| white-noise (σ=1) | full_tree(hat_avg) | 24 | 0.8583 | 0.2794 |
| white-noise (σ=1) | full_tree(l2_refit) | 24 | 0.8128 | 0.0167 |
| white-noise (σ=1) | full_tree(huber_refit) | 24 | 0.8128 | 0.0167 |
| noisy-sine (σ=5) | prune | 1873 | 4.0131 | 1.5690 |
| noisy-sine (σ=5) | prune(refit=True) | 1873 | 3.9696 | 1.3163 |
| noisy-sine (σ=5) | full_tree(interp) | 20363 | 4.5930 | 3.5690 |
| noisy-sine (σ=5) | full_tree(hat_avg) | 20363 | 8.0206 | 7.3536 |
| noisy-sine (σ=5) | full_tree(l2_refit) | 20363 | 3.7240 | 2.3396 |
| noisy-sine (σ=5) | full_tree(huber_refit) | 20363 | 3.7267 | 2.3401 |

## Experiment 5: Partition Independence & Runtime

### 5a. 24h Whole vs. 24 x 1h Independent Blocks

| Signal | Method | Whole k | Stitched k | Exact Timestamp Overlap (Whole vs Stitched) |
|---|---|---:|---:|---:|
| vibration | prune (default) | 494 | 439 | 19.6% |
| vibration | full_tree_local | 13851 | 13851 | 100.0% |
| temperature | prune (default) | 9685 | 11224 | 64.4% |
| temperature | full_tree_local | 46548 | 46548 | 100.0% |

### 5b. Runtime per 1-Day 1 Hz Signal (86,400 samples, mean across 4 signals x 3 reps)

| Method | ms / 86,400-sample day | Relative to `prune` |
|---|---:|---:|
| prune | 19.54 ms | 1.00x |
| prune(refit=True) | 19.87 ms | 1.02x |
| full_tree(interp) | 21.19 ms | 1.08x |
| full_tree(l2_refit) | 22.11 ms | 1.13x |
| full_tree(huber_refit) | 32.60 ms | 1.67x |
| sparse_tree(interp) | 29.09 ms | 1.49x |
| biased_prune(b=2, interp) | 28.74 ms | 1.47x |
| uniform_grid(interp) | 6.80 ms | 0.35x |

_Total experiment wall time: 137.1 s_
