# signewton.prune speed (bench/prune.py, 2026-12-06, AC power)

arm64, Darwin 25.6.0, Python 3.11.13, numpy 2.4.6; one thread, best of 5, 1 s scans (datetime64[ns] times).

rank: the O(n log n) ranking pass. prune: the rmse pass (rank, the count, 2 refinement passes). max_error: prune with max_error = 1% of the range (the max_error pass, farthest reach). + cap: the same with max_points = n / 100, which binds on the noisy signals (then max_error is relaxed to the tightest bound that fits: a bisection over the max_error pass). refit: prune with refit=True (the rmse pass, then least-squares values at the kept times). Times are added to rank's. Each call is timed on its own, so a difference below ~0.05 ms at 3,600 points is run-to-run noise.

(generated in 68 s)

| n | signal | rank | ns/point | prune | max_error | max_error + cap | refit | points kept (prune / max_error / + cap) |
|---|---|---|---|---|---|---|---|---|
| 3,600 | smooth + noise | 0.37 ms | 103 | +0.19 ms (+52%) | +0.30 ms (+80%) | +0.25 ms (+68%) | +0.17 ms (+46%) | 151 / 3,057 / 35 |
| 3,600 | random walk + noise | 0.46 ms | 127 | +0.13 ms (+28%) | +0.23 ms (+50%) | +0.22 ms (+48%) | +0.18 ms (+40%) | 55 / 3,222 / 36 |
| 3,600 | steps | 0.34 ms | 94 | +0.14 ms (+40%) | +0.15 ms (+45%) | +0.13 ms (+38%) | +0.16 ms (+47%) | 18 / 18 / 18 |
| 3,600 | white noise | 0.46 ms | 129 | +0.13 ms (+27%) | +0.16 ms (+33%) | +0.15 ms (+32%) | +0.07 ms (+16%) | 9 / 3,441 / 26 |
| 3,600 | vibration | 0.36 ms | 101 | +0.14 ms (+39%) | +0.25 ms (+69%) | +0.20 ms (+55%) | +0.15 ms (+42%) | 290 / 2,674 / 36 |
| 86,400 | smooth + noise | 15.52 ms | 180 | +3.41 ms (+22%) | +3.85 ms (+25%) | +3.92 ms (+25%) | +3.91 ms (+25%) | 4,669 / 5,369 / 864 |
| 86,400 | random walk + noise | 17.03 ms | 197 | +3.15 ms (+19%) | +5.96 ms (+35%) | +5.40 ms (+32%) | +3.70 ms (+22%) | 2,200 / 62,000 / 850 |
| 86,400 | steps | 14.41 ms | 167 | +3.16 ms (+22%) | +3.50 ms (+24%) | +3.54 ms (+25%) | +3.55 ms (+25%) | 328 / 328 / 328 |
| 86,400 | white noise | 17.35 ms | 201 | +2.07 ms (+12%) | +4.41 ms (+25%) | +5.62 ms (+32%) | +2.45 ms (+14%) | 8 / 81,392 / 864 |
| 86,400 | vibration | 16.19 ms | 187 | +3.41 ms (+21%) | +6.02 ms (+37%) | +5.37 ms (+33%) | +4.02 ms (+25%) | 8,938 / 63,916 / 825 |
| 1,000,000 | smooth + noise | 319.05 ms | 319 | +39.91 ms (+13%) | +46.96 ms (+15%) | +456.26 ms (+143%) | +49.72 ms (+16%) | 71,712 / 71,714 / 10,000 |
| 1,000,000 | random walk + noise | 355.19 ms | 355 | +39.05 ms (+11%) | +47.06 ms (+13%) | +45.26 ms (+13%) | +45.64 ms (+13%) | 58,969 / 104,946 / 9,917 |
| 1,000,000 | steps | 240.95 ms | 241 | +37.09 ms (+15%) | +41.40 ms (+17%) | +41.48 ms (+17%) | +41.52 ms (+17%) | 4,593 / 4,593 / 4,593 |
| 1,000,000 | white noise | 353.23 ms | 353 | +31.51 ms (+9%) | +60.93 ms (+17%) | +63.67 ms (+18%) | +33.81 ms (+10%) | 25 / 936,087 / 9,906 |
| 1,000,000 | vibration | 350.48 ms | 350 | +39.37 ms (+11%) | +68.23 ms (+19%) | +60.30 ms (+17%) | +43.97 ms (+13%) | 115,939 / 732,480 / 9,861 |
