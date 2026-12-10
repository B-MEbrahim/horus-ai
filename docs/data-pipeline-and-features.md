# Data pipeline and features

**Scope:** how raw tower recordings become model inputs, and how the same logic is reused at serving time.
**Written from:** design decisions and code shared during development. Function names and file paths may have drifted, so check the code when in doubt. The code is the source of truth for behavior, and this file is the source for the reasons.
**Related docs:** `docs/offset-statistics.md` (what the signal looks like), `docs/modeling-results.md` (what the detectors achieve).

## 1. Raw data

- The network team simulates 4 towers (ovs1-4) as Open vSwitches running PTP (a protocol that keeps clocks in sync). A data agent on each tower records timing information.
- **One JSONL file per tower.** Columns: `kind, ts_wall, ts_mono, tower_id, event, from_state, to_state, gm_identity, raw, seq, master_offset_ns, freq_ppb, path_delay_ns, servo_state, port_state`.
- `kind=sample` rows are the measurements. `kind=event` rows are state-change logs. In the files, event rows sit at the end after all sample rows. Only samples are used.
- `servo_state` is the clock-servo state: `s0`, `s1`, `s2`. **Only `s2` (locked) is used.** Other states mean the tower is not yet synchronized and the offset is not meaningful.
- The first 80 rows of each new file have no `gm_identity`. They are dropped, so a usable row needs `kind=sample`, `servo_state=s2` and a non-empty `gm_identity`.
- `master_offset_ns` is the tower's offset measured against the Grandmaster Clock (confirmed with the network team). `freq_ppb` is the clock frequency correction, and `path_delay_ns` is the measured network delay.
- `seq` runs 1 to N per tower. `ts_mono` is in seconds.
- **Time columns:** `ts_mono` is not a common clock across towers. `ts_wall` agrees across towers. Never compare `ts_mono` between towers.

## 2. Loading and alignment

| Step | Where | What it does |
|---|---|---|
| Load | `data/loader.py` | `load_tower_series` returns time and offsets of locked `s2` samples. `load_towers`, `load_tower_frame`, `load_tower_frames` load several towers or full frames. |
| Align | `data/align.py` | `align_towers` matches samples across towers (tolerance 0.15 s, max reused fraction 0.01). |
| Refine | `data/prepare.py` | `refine_alignment` corrects the remaining row shift using the cross-correlation peak. |
| Check | `scripts/check_alignment.py` | Prints lag tables between tower pairs. |

**Why alignment matters.** Peer features compare towers sample by sample. A shift of even one row (0.125 s) between towers adds noise to every peer feature.

**The rule: after loading, the correlation between every pair of towers must peak at lag 0.** On the 3 h train/validation recording the correlation peak values are 0.736-0.840. Before `refine_alignment` was called, the repo's `load_aligned_recording` was off by up to 3 rows (lag peaks from -2 to +3). Always run the lag check after any change to loading or alignment.

Early finding on older recordings (re-verify on new data): aligning by row counted from the end of each file worked better than aligning by timestamp.

## 3. Continuous stretches

Windows must never straddle a gap or a lock loss. `features/stretches.py` finds stretches where all towers are locked (`find_locked_stretches(locked, min_length)` returns `(start, end)` runs with `end` exclusive). `AGENTS.md` refers to `find_stretches` for gap-free stretches, so check which of the two is current and whether it handles time gaps. Offline windows must stay inside one stretch.

## 4. Windows and features

- `features/config.py`: `FeatureConfig` with `window_size = 30` and `sample_rate_hz = 8`, so one window covers 3.75 s. **This is the single source of truth.** The training script saves the window size inside the model artifact and the service reads it from there.
- `features/window.py`: `window_to_features` computes per-tower features from one window of `(offset, freq, path_delay)`; `window_to_all_features` adds the peer features.
- `features/dataset.py`: `build_feature_matrix` builds the offline training matrix for a target tower inside a continuous all-locked stretch.

**The 15 features:**

| Group | Count | Features |
|---|---|---|
| Offset | 7 | `offset_mean`, `offset_min`, `offset_max`, `offset_std`, `offset_slope`, `offset_max_step`, `offset_diff_std` |
| Frequency | 2 | `freq_mean`, `freq_std` |
| Path delay | 2 | `delay_mean`, `delay_std` |
| Peer (cross-tower) | 4 | `peer_delta_mean`, `peer_delta_std`, `peer_delta_max_step`, `peer_delta_slope` |

`peer_delta` = the target tower's offset minus the **median of the other towers' offsets**, sample by sample. Cross-tower features were deliberately moved into semester 1.

**Labels.** A window is labelled attack if **any sample inside it is attacked**. When the target tower is not the attacked tower, its labels are all False.

**What the data says about these features** is in `docs/modeling-results.md` (section 4): for sudden jumps only `peer_delta_mean` and `offset_mean` clearly react, and the other 13 mostly add noise.

## 5. Attack injection

`data/attacks.py` adds a time-push attack to a clean `master_offset_ns` series and returns the attacked series with labels.

- Types: `sudden_jump` (a constant offset added from the start time) and gradual drift. Current focus is sudden jump only.
- When `duration_s` ends, the attack stops completely: the added offset and the labels both return to 0 (no lingering offset).
- Helpers: `inject_attack`, `pick_starts` (random start times), `inject_schedule`.
- The attack is injected into the **raw signal before windowing** (so every feature, including the peer features, sees it consistently).
- Evaluated jump sizes: 0.22, 0.35, 0.44, 0.66, 1.1, 2.2 ms. Duration 60 s, one attacked tower at a time (confirmed with the network team).

## 6. Preparing training data (`training/prepare.py`)

1. Load and align the towers, then find continuous stretches.
2. **Split by time** (not randomly), per stretch, using train and validation fractions. The detector is trained on clean data only.
3. Build train, validation and test feature windows into `PreparedTrainingData`.
4. Validation: one injected attack per attack type and tower, starting at a fixed fraction of the validation segment.
5. Test: one injected attack per attack type and tower, starting at the first sample of the test segment.

`evaluation/debounce.py` raises an alarm only after N consecutive anomalous windows (`AlertDebouncer` for streaming, a batch version for offline). `evaluation/events.py` measures detection delay from the first window labelled attack to the end of the first alarm window. See `docs/modeling-results.md`, caveat 2, for how this differs from the notebook's delay.

## 7. Detectors and training

- `models/` has `BaseDetector` with `fit`, `score`, `predict` on 2D arrays of shape `(n_samples, n_features)`, a quantile `threshold_` learned at fit, and a `metadata_` dict that stores window size and feature names inside the saved artifact. It does **no feature scaling**.
- First concrete model: `IsolationForestDetector` (parameters in `configs.py`). Planned: One-Class SVM, LSTM autoencoder, Extended Kalman Filter.
- **Scores: higher means more anomalous.** scikit-learn's `IsolationForest.score_samples` returns the opposite, so it is inverted.
- One shared model serves all 4 towers.
- Training CLI: `uv run python -m horus_ai.training.train --output artifacts/isolation_forest.joblib`. It writes a `.joblib.json` sidecar with feature order and operating-point settings. Training and serving must keep the same features and window.
- Threshold and debounce are chosen on validation data. Report them on held-out test data.

## 8. Serving (`api/`)

- `schemas.py`: `TimingSample` (input) and `Verdict` (output).
- `service.py`: `DetectionService` keeps a sliding window per tower (and peer buffers for the cross-tower features). Statuses: `warming_up` (window not full yet), `scoring`, `lock_lost`. Only `s2` samples enter the buffer.
- FastAPI app: `/health` and `/predict`, model loaded at startup, per-request timing middleware.
- First timing measurement with the placeholder detector: about 3.5 ms per request. This is the REST baseline for the gRPC comparison planned for semester 2.
- **Known gap:** the telemetry agent's live mode posts batches to `/ingest`, but the app exposes `/predict`. The live path is not end-to-end yet.
- Docker: training-only libraries (such as PyTorch) are kept out of the serving image through a separate uv dependency group.

## 9. Gotchas

1. Tower alignment must be verified every time (lag peak at 0).
2. Filter `gm_identity`, `servo_state=s2`, and `kind=sample`.
3. ovs1 has natural noise episodes (see `docs/offset-statistics.md`). Decide on purpose how they enter training and thresholds.
4. Never hard-code the window size outside `features/config.py`.
5. The model must see the same feature order at serving as in training (the metadata sidecar records it).
6. MLflow is planned (`tracking/mlflow_utils.py`) but the file is still empty.