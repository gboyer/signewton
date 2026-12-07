# signewton.prune speed (bench/prune.py, 2026-12-06, AC power)

arm64, Darwin 25.6.0, Python 3.11.13, numpy 2.4.6; one thread, best of 5, 1 s scans (datetime64[ns] times).

rank: the O(n log n) ranking pass. prune: the rmse pass (rank, the count, 2 refinement passes). max_error: prune with max_error = 1% of the range (the max_error pass, farthest reach). + cap: the same with max_points = n / 100, which binds on the noisy signals (then max_error is relaxed to the tightest bound that fits: a bisection over the max_error pass). refit: prune with refit=True (the rmse pass, then least-squares values at the kept times). Times are added to rank's. Each call is timed on its own, so a difference below ~0.05 ms at 3,600 points is run-to-run noise.

(generated in 68 s)

| n | signal | rank | ns/point | prune | max_error | max_error + cap | refit | points kept (prune / max_error / + cap) |
|---|---|---|---|---|---|---|---|---|
| 3,600 | smooth + noise | 0.40 ms | 112 | +0.17 ms (+43%) | +0.27 ms (+67%) | +0.23 ms (+58%) | +0.14 ms (+34%) | 143 / 3,054 / 35 |
| 3,600 | random walk + noise | 0.45 ms | 124 | +0.12 ms (+28%) | +0.22 ms (+50%) | +0.17 ms (+38%) | +0.09 ms (+21%) | 49 / 3,220 / 36 |
| 3,600 | steps | 0.34 ms | 93 | +0.12 ms (+37%) | +0.15 ms (+46%) | +0.12 ms (+36%) | +0.12 ms (+36%) | 17 / 17 / 17 |
| 3,600 | white noise | 0.45 ms | 126 | +0.12 ms (+27%) | +0.22 ms (+48%) | +0.22 ms (+49%) | +0.04 ms (+10%) | 8 / 3,441 / 26 |
| 3,600 | vibration | 0.38 ms | 106 | +0.10 ms (+27%) | +0.21 ms (+54%) | +0.17 ms (+46%) | +0.12 ms (+30%) | 287 / 2,672 / 36 |
| 86,400 | smooth + noise | 14.71 ms | 170 | +3.56 ms (+24%) | +4.00 ms (+27%) | +4.21 ms (+29%) | +4.30 ms (+29%) | 3,997 / 4,809 / 864 |
| 86,400 | random walk + noise | 15.76 ms | 182 | +2.71 ms (+17%) | +6.31 ms (+40%) | +5.71 ms (+36%) | +3.19 ms (+20%) | 865 / 61,537 / 850 |
| 86,400 | steps | 13.78 ms | 159 | +2.92 ms (+21%) | +3.77 ms (+27%) | +2.95 ms (+21%) | +3.55 ms (+26%) | 315 / 315 / 315 |
| 86,400 | white noise | 15.85 ms | 183 | +2.28 ms (+14%) | +4.74 ms (+30%) | +5.97 ms (+38%) | +2.76 ms (+17%) | 8 / 81,392 / 864 |
| 86,400 | vibration | 15.24 ms | 176 | +3.20 ms (+21%) | +5.27 ms (+35%) | +5.12 ms (+34%) | +3.66 ms (+24%) | 8,563 / 63,830 / 825 |
| 1,000,000 | smooth + noise | 308.50 ms | 309 | +46.58 ms (+15%) | +50.92 ms (+17%) | +493.75 ms (+160%) | +52.15 ms (+17%) | 62,473 / 62,476 / 10,000 |
| 1,000,000 | random walk + noise | 335.35 ms | 335 | +40.99 ms (+12%) | +47.48 ms (+14%) | +47.73 ms (+14%) | +75.46 ms (+23%) | 42,104 / 94,602 / 9,917 |
| 1,000,000 | steps | 238.11 ms | 238 | +32.58 ms (+14%) | +38.05 ms (+16%) | +39.54 ms (+17%) | +37.73 ms (+16%) | 4,676 / 4,676 / 4,676 |
| 1,000,000 | white noise | 346.57 ms | 347 | +26.44 ms (+8%) | +56.63 ms (+16%) | +58.85 ms (+17%) | +29.43 ms (+8%) | 10 / 936,086 / 9,906 |
| 1,000,000 | vibration | 333.37 ms | 333 | +40.24 ms (+12%) | +71.44 ms (+21%) | +63.85 ms (+19%) | +46.04 ms (+14%) | 108,143 / 731,232 / 9,861 |
