# Offset statistics and findings

**Dataset:** the 3-hour train/validation recording from the network team (4 towers, ovs1-4). Numbers from older short recordings are not valid and were deliberately deleted.
**Signal:** `master_offset_ns`, the tower's clock offset measured against the Grandmaster Clock, at 8 Hz.
**Source:** the raw-offset notebook (8 steps). Statistics for the 3-hour test recording are not recorded in this file.
**Related docs:** `docs/data-pipeline-and-features.md`, `docs/modeling-results.md`.

Plain-language note: "offset" is how far a tower's clock is from the trusted clock. In a healthy network it wobbles around 0 because of natural timing noise. A time-push attack adds a constant extra offset on top of that wobble, so detecting it means telling a real shift from normal wobble.

## 1. Data and basic facts

| Item | ovs1 | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|
| Usable rows (after filters) | 86,260 | 86,260 | 86,259 | 86,260 |
| Std (µs) | 276 | 239 | 229 | 247 |
| Min (ms) | -3.13 | -1.02 | -1.06 | -1.06 |
| Max (ms) | +4.41 | +1.65 | +2.15 | +1.56 |

- Duration about 10,789.8 s. Median time step 0.125 s (8 Hz), max time step 0.127-0.134 s. No NaNs, int64, resolution 1 ns.
- Filters applied: `kind=sample`, `servo_state=s2`, and a non-empty `gm_identity`. The first 80 rows of each file have no `gm_identity` and are dropped.
- Means are near 0 (within tens of ns). Medians are about +9.5 to +11.9 µs.

## 2. Noise level (robust statistics)

Robust sigma here is the IQR divided by 1.349 (the equivalent of a standard deviation that ignores outliers).

| Statistic | ovs1 | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|
| **Robust sigma (µs)** | **234.4** | **217.1** | **208.1** | **226.8** |
| IQR (µs) | 316 | 293 | 282 | 307 |
| Std / robust sigma | 1.18 | 1.10 | 1.10 | 1.09 |
| Skew | 0.08 | -0.26 | -0.30 | -0.29 |
| Excess kurtosis | 12.74 | 1.19 | 1.32 | 1.05 |
| % beyond 5 robust sigma | 0.26 | 0.02 | 0.03 | 0.02 |
| % beyond 10 robust sigma | 0.07 | 0.00 | 0.00 | 0.00 |
| 0.1% / 99.9% quantiles (µs) | -1389 / +1421 | -869 / +897 | -840 / +854 | -893 / +878 |
| 1% / 99% quantiles (µs) | -800 / +572 | -708 / +544 | -684 / +515 | -730 / +557 |

- The central 99% of each tower looks bell-shaped.
- ovs2-4 are well-behaved. ovs1 has heavy tails, caused by its episodes (section 3).
- Rule of thumb used everywhere: **1 sigma is about 220 µs.** Jump sizes are expressed as multiples of it (0.22 ms = 1 sigma, 0.44 ms = 2, 0.66 ms = 3, 1.1 ms = 5, 2.2 ms = 10, 4.4 ms = 20).

## 3. Natural events and stability

**ovs1 episodes.** ovs1 has three clusters of large spikes that the other towers do not show:
- near 111-116 s, near 10,390-10,429 s, and near 10,617-10,623 s;
- 11 events beyond 10 robust sigma, all inside these clusters, with peaks between +4.41 ms and -3.13 ms and alternating sign.

In the analysis, the windows 105-125 s, 10,385-10,435 s and 10,610-10,630 s are removed when computing "clean" statistics.

**Other spikes.**
- ovs2 and ovs4 have no events beyond 10 robust sigma. ovs3 has one single-sample +2.15 ms spike at 9,085 s.
- In a 60 s zoom, a couple of spikes (about 22.5 s and 38.8 s) appear on several towers at the same moment. Shared spikes cancel in the peer difference (section 6).

**Stability over time** (30 s blocks, 359 per tower):

| Statistic | ovs1 | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|
| Block-median std / overall robust sigma | 0.102 | 0.079 | 0.082 | 0.082 |
| Block-median range (µs) | 352 | 123 | 111 | 110 |
| Block robust sigma, min-max (µs) | 176-1074 | 170-274 | 166-258 | 177-282 |
| Trend over sigma | 0.000 | 0.003 | 0.006 | 0.007 |

- ovs2-4 are flat and stationary. ovs1 changes only around its episodes (block sigma reaches about 1.07 ms near 10,430 s).
- Not examined yet: the last few hundred seconds of all four towers may sit slightly higher in block sigma.

## 4. Time structure (autocorrelation and Allan deviation)

Computed on data winsorized at median ± 6 robust sigma.

- **Autocorrelation is weak.** Lag-1 is 0.07-0.10, lag-5 is 0.016-0.034, and it falls inside the noise band after about 9-17 samples. A recurring bump appears at lags 8, 16, 24, 32 (every 1 s), and slightly negative values around lags 35-40.
- **Variance inflation** from the correlation: 1.6-2.2, so the effective number of independent samples is about 39-54k instead of 86k.
- **Allan deviation** (how noise changes when averaged over longer times), ovs1 / ovs2 / ovs3 / ovs4:

| Averaging time | ovs1 | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|
| 0.125 s | 253 µs | 231 | 219 | 238 |
| 1 s | 97 | 89 | 85 | 92 |
| 8 s | 49 | 44 | 44 | 47 |
| 64 s | 10.3 | 6.3 | 7.8 | 8.0 |

Compared to pure white noise (averaging n samples divides noise by √n):
- up to about 1-2 s the noise behaves like white noise (ratio 0.96-1.06);
- between about 4 and 30 s it is **above** the white-noise line (ratio 1.47-1.55 at 8 s), ovs1 most;
- beyond about 40 s it falls **below** it (ratio 0.59-0.88 at 64 s).

Interpretation (not tested): averaging helps almost as well as √n for short windows, helps less for windows of several seconds, and helps more than √n for very long windows. The last point is consistent with the clock being pulled back toward its reference.

## 5. Natural steps

A "step" at time t is the mean of the k samples after t minus the mean of the k samples before t. It measures how large a jump normal noise alone can fake. k = 1 means 0.125 s, k = 17 about 2.1 s, k = 129 about 16 s.

**Typical step (µs), raw offset:**

| k | ovs1 (all data) | ovs1 (episodes removed) | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|---|
| 1 | 320 | 319 | 297 | 280 | 308 |
| 17 | 98 | 97 | 91 | 90 | 94 |
| 129 | 43 | 43 | 41 | 42 | 44 |

**Largest step ever seen in clean data (ovs1 with episodes removed, ovs2-4), µs, up or down:**

| k | 1 | 3 | 5 | 9 | 17 | 33 | 65 | 129 |
|---|---|---|---|---|---|---|---|---|
| Largest | 2000-2500 | 900-1000 | 670-750 | 490-570 | 360-450 | 270-390 | 250-310 | 150-180 |

- For ovs1 **with** the episodes, the largest steps are much bigger (about 4.9 ms at k = 1, still 0.83 ms at k = 129).
- The "largest clean step" is the threshold used by the step detector in `docs/modeling-results.md`. It is deliberately conservative: it gives zero alarms on clean data outside the ovs1 episodes.

## 6. Peer difference (own offset minus the other towers)

All four towers share much of their short-term noise. Subtracting the other towers removes it.

**Alignment needed.** Cross-tower correlation peaks at 0.736-0.840. After simple end-alignment, ovs2 and ovs4 sat one row (0.125 s) away from ovs1 and ovs3. The corrected shifts versus ovs1 were ovs2 -1, ovs3 0, ovs4 -1, leaving 86,258 aligned rows. Peer statistics computed on misaligned data were discarded.

**Noise reduction (aligned data):**

| | ovs1 | ovs2 | ovs3 | ovs4 |
|---|---|---|---|---|
| Raw robust sigma (µs) | 234 | 217 | 208 | 227 |
| Peer-difference robust sigma (µs) | 141 | 103 | 109 | 117 |
| Ratio | 0.603 | 0.473 | 0.524 | 0.517 |

**The benefit shrinks as the window grows.** Ratio of the typical peer step to the typical raw step:

| k | 1 | 3 | 5 | 9 | 17 | 33 | 65 | 129 |
|---|---|---|---|---|---|---|---|---|
| Peer / raw | 0.44-0.56 | 0.47-0.57 | 0.49-0.59 | 0.52-0.62 | 0.59-0.68 | 0.71-0.77 | 0.89-0.92 | 0.97-1.05 |

So the peer difference roughly halves the noise on short windows (under a few seconds) but gives almost no gain beyond about 8-16 s. ovs1 with all data keeps its big episode steps in the peer difference (ratio to raw about 0.9-1.15), so the episodes are not shared noise. They are specific to ovs1.

## 7. How big a jump can be detected

Experiment: inject sudden jumps at random times, use the largest clean step as threshold, and find the fastest window that detects 95% or more of the jumps. Fastest reliable delay in seconds (mean over towers):

| Jump (µs) | Peer difference | Raw |
|---|---|---|
| 220 | 12.69 | 12.69 |
| 300 | 8.81 | 9.22 |
| 350 | 7.59 | 7.94 |
| 400 | 1.66 | 5.53 |
| 440 | 1.53 | 5.16 |
| 550 | 0.72 | 1.59 |
| 660 | 0.50 | 1.34 |
| 880 | 0.38 | 0.75 |
| 1100 | 0.28 | 0.50 |
| 1650 | 0.25 | 0.25 |
| 2200 | 0.125 | 0.25 |

- **There is a sharp drop between 350 and 400 µs** (in the peer difference). Below it, detection takes 8-13 s (long windows); above it, under 2 s.
- Jumps of 0.22 ms (about 1 sigma) are only reliable with very long windows (32 s) and are barely worth treating as "fast detection".
- The event-level scoring through the real injector gave the same picture (see `docs/modeling-results.md`).

## 8. Practical consequences

1. Detection limit with a simple detector: about 0.4 ms for fast detection, about 0.2 ms with a delay of 13 s or more.
2. Always compare to the **peer difference**, not only the raw offset, for windows under a few seconds.
3. Never put the ovs1 episodes into threshold selection without deciding on purpose how to treat them (see `docs/modeling-results.md`, open problems).
4. If the network team changes the setup, recompute robust sigma first. All jump sizes are tied to it.
5. Statistics here come from one 3 h recording. Check them on the test recording before treating them as general.