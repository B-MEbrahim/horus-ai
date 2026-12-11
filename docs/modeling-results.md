# Modeling results

**Dataset:** the 3-hour train/validation recording from the network team (4 towers, ovs1-4). Older short recordings are not used and their numbers are not valid.
**Status:** work in progress. Last updated after the Isolation Forest run (step 10) and the feature-separation check (step 11). The 3-hour test recording is not used for any result in this file yet.
**Related docs:** `docs/offset-statistics.md` (noise and natural steps), `docs/data-pipeline-and-features.md` (alignment, windows, features).

## 1. Shared setup

| Item | Value |
|---|---|
| Attack type | sudden jump (a constant offset added for `duration_s`, then back to 0) |
| Jump sizes tested | 0.22, 0.35, 0.44, 0.66, 1.1, 2.2 ms |
| Attack duration | 60 s |
| Attacked towers | one tower at a time (confirmed with the network team) |
| Window | 30 samples = 3.75 s at 8 Hz |
| Features | 15 per window: 11 per-tower (offset, freq, path-delay statistics) + 4 `peer_delta` features (own offset minus the median of the peers) |
| Window label | attack if any sample inside the window is attacked |
| Alarm rule | debounce: alarm after 3 consecutive anomalous windows |
| False-alarm budget | about 1 alarm episode per hour per tower (default, no external reference) |
| Threshold choice | on validation data only |

## 2. Baseline: the step detector

A simple detector on the raw offset (or on the peer difference): compare the mean of the last k samples with the mean of the previous k samples. Alarm if the difference exceeds the **largest step seen in clean data** (episodes removed). It has no training and no ML.

**Event-level scoring through the real injector** (80 attacks per size, "reliable" = detected in 95% or more of attacks). Fastest reliable delay in seconds, peer difference / raw, with the winning window size in samples:

| Jump | Peer difference | Raw | Winning window (peer / raw) |
|---|---|---|---|
| 0.22 ms | 12.80 | 12.89 | 257 / 257 |
| 0.35 ms | 7.80 | 8.05 | 129 / 129 |
| 0.44 ms | 0.906 | 5.156 | 9 / 65 |
| 0.66 ms | 0.469 | 1.234 | 5 / 17 |
| 1.1 ms | 0.281 | 0.453 | 3 / 5 |
| 2.2 ms | 0.125 | 0.250 | 1 / 3 |

Findings:
- There is a sharp drop in delay between about 350 and 400 µs. Below that, a jump is hidden by natural noise and only very long windows (8-13 s) catch it. At 0.44 ms and above, detection is fast.
- The peer difference helps most for jumps of 0.44 ms and above (up to about 5x faster at 0.44 ms), because it cancels the noise shared by all towers (peer sigma is about half the raw sigma).
- Zero alarm clusters on clean data outside the ovs1 episodes.
- The three ovs1 noise episodes cause 3 alarm clusters at every window from 1 to 65 samples (raw and peer). These are real false alarms from natural events and are not attacks.

**On the validation hour (40 attacks per size), step baseline:**

| Jump | Detection rate | Median delay |
|---|---|---|
| 0.22 ms | 100% | 11.875 s |
| 0.35 ms | 100% | 7.75 s |
| 0.44 ms | 92.5% | 0.875 s |
| 0.66 ms | 100% | 0.5 s |
| 1.1 ms | 100% | 0.25 s |
| 2.2 ms | 100% | 0.125 s |

## 3. Isolation Forest (first run, step 10)

Setup: `IsolationForestDetector`, window 30, 15 features, trained on the first 2 hours with the first ovs1 episode cut out (57,024 training windows), debounce 3, threshold 0.7181 chosen for 1 false-alarm episode per hour per tower.

| Jump | Detection rate | Median delay |
|---|---|---|
| 0.22 ms | 0% | none |
| 0.35 ms | 0% | none |
| 0.44 ms | 0% | none |
| 0.66 ms | 0% | none |
| 1.1 ms | 2.5% | 10.5 s |
| 2.2 ms | 45% | 1.44 s |

- 0 false alarms outside the ovs1 episodes on all towers.
- 5 alarm episodes inside the two ovs1 episodes in the validation hours (ovs1 only, none on ovs2-4).
- **The Isolation Forest is far worse than the step baseline at every size.** It does not yet detect anything below 2.2 ms reliably.

### 3b. Isolation Forest on only the 2 useful features (failed experiment)

Setup: `IsolationForestDetector`, window 30, trained on clean validation windows (~228,084 training windows across 4 towers), using only `offset_mean` and `peer_delta_mean` — the two features Step 11 identified as the only ones that move under a jump. Debounce 3, threshold chosen on clean validation data for 1 false-alarm episode per hour per tower (threshold ~0.76).

| Jump | Detection rate | Median delay |
|------|----------------|--------------|
| 0.22 ms | 0% | none |
| 0.35 ms | 0% | none |
| 0.44 ms | 0% | none |
| 0.66 ms | 0% | none |
| 1.1 ms | 0% | none |
| 2.2 ms | 0% | none |

- 0 false alarms on clean data (perfect specificity).
- 0 detections at every size — the detector never flags an attacked window.

Interpretation: with only two correlated level-shift features, the Isolation Forest's random axis-aligned splits do not isolate the attacked region well, and pushing the threshold up for zero false alarms puts all attacked windows on the "normal" side. This **confirms** the dilution hypothesis in Section 5, but more strongly than expected: even with only the two useful features, the Isolation Forest does not match the step baseline. A direct robust threshold on `peer_delta_mean` (or `offset_mean`) is the right detector for this attack, not an ML model.

## 4. Which features see the attack (step 11)

For windows that are fully inside an attack, the shift of each feature in units of the clean robust sigma:

| Feature | 0.44 ms | 0.66 ms | 1.1 ms | 2.2 ms | Most extreme clean window |
|---|---|---|---|---|---|
| `peer_delta_mean` | 9.2 | 13.8 | 23.0 | 46.1 | 5.0 |
| `offset_mean` | 7.8 | 11.7 | 19.5 | 38.9 | 4.5 |
| `offset_max` | 3.3 | 4.9 | 8.2 | 16.6 | 12.8 |
| `offset_min` | 2.0 | 3.0 | 4.9 | 9.9 | 2.8 |
| the other 11 features | about 0 | about 0 | about 0 | about 0 | up to 14.9 (`peer_delta_max_step`) |

Share of fully-attacked windows that go beyond the most extreme clean window:
- `peer_delta_mean` and `offset_mean`: **1.00 at every size**.
- `offset_min`: 0.13 / 0.59 / 1.00 / 1.00.
- `offset_max`: 0 / 0 / 0.01 / 1.00 (its clean extreme is large, so it is not useful alone).
- All others: 0.

Only two of the 15 features (`peer_delta_mean`, `offset_mean`) cleanly separate attacked windows from clean ones at every size. The other 11-13 features carry no attack signal in a sudden jump and have some large clean values (rare outliers up to about 15 robust sigmas).

## 5. Working hypothesis (confirmed by experiment 3b)

The Isolation Forest isolates points using random splits over all 15 features. If 13 features carry no attack signal, most random splits cannot separate attacked windows from clean ones, so their path lengths stay normal and the score barely changes. The two useful features are diluted. This explains why a detector that looks only at the offset level (the step baseline) wins.

Experiment 3b confirmed the hypothesis: even with only the two useful features (`offset_mean`, `peer_delta_mean`), the Isolation Forest detects nothing at any jump size (0% detection rate). A direct robust threshold on `peer_delta_mean` (or `offset_mean`) is the right detector for this attack, not an ML model.

## 6. Caveats on these numbers

1. **Alignment.** Before `refine_alignment` was added to `prepare.py`, the repo's aligned output was off by up to 3 rows between towers (lag peaks of -2 to +3 instead of 0). Peer features are sensitive to this. The step 10 Isolation Forest run may have used misaligned data. **Re-run it** after confirming that all six tower pairs peak at lag 0.
2. **Delay definitions differ.** The step baseline notebook and the repo's `events.py` measure delay differently (the repo version measures from the first window labelled attack, which includes window length). Do not compare delays across the two tables without checking this.
3. **The ovs1 episodes.** Large natural spike clusters on ovs1 trigger false alarms for every detector tried so far. They are not attacks. How to treat them (train without them, accept the alarms, or add a rule) is undecided.
4. **Small numbers.** Rates are based on 40 attacks per size (validation) and 80 per size (notebook), so differences of a few percent are not meaningful.
5. Thresholds were selected on validation data. Final numbers must come from the held-out test recording, using the settings chosen on validation.

## 7. Open problems and next experiments

1. Re-run the Isolation Forest after the alignment fix (caveat 1) to get a clean baseline for it.
2. Test the dilution hypothesis: Isolation Forest on only `offset_mean` and `peer_delta_mean`, then adding `offset_min`. If the delay and rate approach the step baseline, the hypothesis holds.
3. Try simple scores on the two good features (for example a robust z-score or a distance to the clean median) and see whether they match the step baseline.
4. Decide whether to keep the Isolation Forest at all, or use the step detector as the main method with an ML model as a second opinion for other attack types (gradual drift is not covered yet).
5. Decide how to handle the ovs1 episodes.
6. Window size: only 30 samples has been tried. The step baseline shows that small jumps need 129-257 samples, while large jumps need 1-5.
7. Log every experiment in MLflow (`tracking/mlflow_utils.py` exists but is not yet used).