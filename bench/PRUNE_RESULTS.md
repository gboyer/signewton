# signewton.prune speed (bench/prune.py, 2026-12-06, AC power)

arm64, Darwin 25.6.0, Python 3.11.13, numpy 2.4.6; one thread, best of 3, 1 s scans (datetime64[ns] times).

rank: the O(n log n) ranking pass. prune: the rmse pass (rank, the count, 2 refinement passes). max_error: prune with max_error = 1% of the range (the max_error pass, farthest reach). + cap: the same with max_points = n / 100, which binds on the noisy signals (then max_error is relaxed to the tightest bound that fits: a bisection over the max_error pass). refit: prune with refit=True (the rmse pass, then least-squares values at the kept times). Times are added to rank's. Each call is timed on its own, so a difference below ~0.05 ms at 3,600 points is run-to-run noise.

(generated in 45 s)

| n | signal | rank | ns/point | prune | max_error | max_error + cap | refit | points kept (prune / max_error / + cap) |
|---|---|---|---|---|---|---|---|---|
| 3,600 | smooth + noise | 0.39 ms | 109 | +0.07 ms (+17%) | +0.11 ms (+27%) | +0.05 ms (+13%) | +0.02 ms (+5%) | 143 / 3,054 / 35 |
| 3,600 | random walk + noise | 0.47 ms | 131 | +0.02 ms (+4%) | +0.07 ms (+16%) | -0.00 ms (-1%) | -0.04 ms (-8%) | 49 / 3,220 / 36 |
| 3,600 | steps | 0.39 ms | 107 | +0.05 ms (+14%) | +0.06 ms (+16%) | +0.06 ms (+15%) | +0.06 ms (+16%) | 17 / 17 / 17 |
| 3,600 | white noise | 0.38 ms | 106 | +0.04 ms (+10%) | +0.11 ms (+28%) | +0.10 ms (+27%) | +0.03 ms (+7%) | 8 / 3,441 / 26 |
| 3,600 | vibration | 0.41 ms | 114 | +0.10 ms (+24%) | +0.08 ms (+21%) | +0.04 ms (+9%) | +0.01 ms (+3%) | 287 / 2,672 / 36 |
| 86,400 | smooth + noise | 14.20 ms | 164 | +2.27 ms (+16%) | +2.55 ms (+18%) | +1.99 ms (+14%) | +2.60 ms (+18%) | 3,997 / 4,809 / 864 |
| 86,400 | random walk + noise | 16.20 ms | 188 | +1.28 ms (+8%) | +3.53 ms (+22%) | +2.37 ms (+15%) | +1.36 ms (+8%) | 865 / 61,537 / 850 |
| 86,400 | steps | 13.56 ms | 157 | +2.35 ms (+17%) | +2.40 ms (+18%) | +2.49 ms (+18%) | +2.46 ms (+18%) | 315 / 315 / 315 |
| 86,400 | white noise | 15.27 ms | 177 | +1.54 ms (+10%) | +3.66 ms (+24%) | +4.26 ms (+28%) | +1.85 ms (+12%) | 8 / 81,392 / 864 |
| 86,400 | vibration | 14.09 ms | 163 | +3.37 ms (+24%) | +5.15 ms (+37%) | +3.69 ms (+26%) | +3.48 ms (+25%) | 8,563 / 63,830 / 825 |
| 1,000,000 | smooth + noise | 315.27 ms | 315 | +55.88 ms (+18%) | +37.61 ms (+12%) | +436.54 ms (+138%) | +45.89 ms (+15%) | 62,473 / 62,476 / 10,000 |
| 1,000,000 | random walk + noise | 335.37 ms | 335 | +40.35 ms (+12%) | +39.13 ms (+12%) | +33.08 ms (+10%) | +29.35 ms (+9%) | 42,104 / 94,602 / 9,917 |
| 1,000,000 | steps | 235.71 ms | 236 | +29.36 ms (+12%) | +31.90 ms (+14%) | +31.69 ms (+13%) | +32.40 ms (+14%) | 5,748 / 5,748 / 5,748 |
| 1,000,000 | white noise | 335.85 ms | 336 | +29.66 ms (+9%) | +57.29 ms (+17%) | +55.20 ms (+16%) | +35.24 ms (+10%) | 10 / 936,086 / 9,906 |
| 1,000,000 | vibration | 350.48 ms | 350 | +27.97 ms (+8%) | +57.03 ms (+16%) | +37.87 ms (+11%) | +33.65 ms (+10%) | 108,143 / 731,232 / 9,861 |
