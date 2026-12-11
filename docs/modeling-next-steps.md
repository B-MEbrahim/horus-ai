# Modeling: Next Steps Plan

**Purpose:** Ordered plan for selecting and freezing the sudden-jump detector after the modeling experiments notebook.  
**Status:** Proposed. Not yet implemented.  
**Related:** `notebooks/horus_modeling_experiments.ipynb`, `docs/modeling-results.md`, `docs/decisions.md`.

## Decisions already made (do not reopen)

- **ovs1 episodes:** Option A — accept the alarms. False-alarm budget is met on clean data outside disturbances; alarms during ovs1 natural noise episodes are expected, logged separately, and not treated as attacks. No suppression rule, no threshold tuning to hide them, no excluding ovs1.
- **Isolation Forest:** not a production candidate (0% detection at all sizes on all-15 features and on the two useful features).
- **One shared model** serves all 4 towers.
- **`window_size`** (30 samples) lives only in `features/config.py`; never hard-code elsewhere.
- **Threshold and debounce** are chosen on validation data; results are reported on the held-out test recording (`datasets/clean/3nov/test/`).
- **Do not tune on test.**

---

## Ordered plan (10 steps)

### Phase 1 — Close the small-jump gap

**Step 1 — Robust-z sigma sweep**  
Run `robustz_peer_mean` and `robustz_means` with sigma multipliers of 3, 4, 5, 6. Threshold still selected on clean validation windows to meet the false-alarm budget; only the z-score cutoff changes.  
*Goal:* See if a different cutoff closes the delay gap vs. the step baseline at 0.22 ms and 0.35 ms without breaking the FA budget.  
*Cost:* Cheap — re-scores the existing feature cache; no retraining.

**Step 2 — OCSVM on reduced feature sets**  
Run One-Class SVM on `peer_mean` only and on `means` (`offset_mean` + `peer_delta_mean`), instead of `all15`.  
*Goal:* Test whether the 13 non-informative features are diluting OCSVM's small-jump sensitivity (same dilution hypothesis that killed Isolation Forest). If OCSVM detects 0.22 ms on 1–2 features, it becomes a viable second candidate for large-jump speed.  
*Cost:* Cheap — re-scores the existing feature cache; no retraining.

**Step 3 — Window size sweep**  
Run the best robust-z config (from Step 1) and the best OCSVM config (from Step 2) at window sizes 15, 30, 60, 129, 257 samples.  
*Goal:* Determine whether one window size works for all jump sizes, or whether small jumps (need long windows) and large jumps (need short windows) require different settings. `features/config.py` is the single source of truth for `window_size`.  
*Cost:* Slow — rebuilds the feature cache for each window size (~1–2 min each).  
*Depends on:* Steps 1 and 2 (to know which model/feature config to sweep).

### Phase 2 — Pick and freeze the model

**Step 4 — Head-to-head comparison**  
Compare final candidates (best robust-z, best OCSVM, step baseline) side by side. Report:
- Detection rate and median delay per jump size
- False-alarm episodes/hour **outside** disturbances (must be ≤ 1)
- Alarms **inside** ovs1 disturbances (expected, logged separately — Option A)
- Fit time and delay vs. jump size curve  
*Depends on:* Steps 1–3.

**Step 5 — Freeze model + threshold + window size + feature set**  
Select one production model. Save the `.joblib.json` metadata sidecar with feature order, window size, operating-point threshold, and debounce setting. Keep model and serving feature/window configuration compatible.  
*Depends on:* Step 4.

**Step 6 — Document the ovs1 decision**  
Add a short entry to `docs/decisions.md` (or `docs/modeling-results.md`) recording that ovs1 natural episodes produce expected, separate alarms (Option A), why suppression was rejected, and that this was accepted.  
*Depends on:* Nothing (can be done before or with Step 5).

### Phase 3 — Held-out test evaluation

**Step 7 — Evaluate once on the test recording**  
Run the frozen model **once** on `datasets/clean/3nov/test/` (separate 3-hour clean recordings reserved for model testing). Use the threshold chosen on validation; do not tune on test.  
*Depends on:* Steps 5–6. Must not happen before the model is frozen.

**Step 8 — Report test results**  
Record detection rate, median delay per jump size, false-alarm episodes/hour on clean test data, and in-disturbance alarms on test. Update `docs/modeling-results.md` with these final numbers.  
*Depends on:* Step 7.

### Phase 4 — Package stable code

**Step 9 — Package the detector helpers**  
Move the stable experiment helpers into `src/horus_ai/evaluation/` (scoring, threshold picking, debounce integration) and `src/horus_ai/tracking/mlflow_utils.py` (logging). Retire notebook-only duplication.  
*Constraint:* Keep `window_size` in `features/config.py` only; never hard-code elsewhere.  
*Depends on:* Step 8 (code is stable after test results).

**Step 10 — Verify build and tests**  
Run `uv build`, `uv sync --no-editable`, and `uv run pytest` to confirm the packaged YAML config and tests pass.  
*Depends on:* Step 9.

---

## Recommended execution order

```
Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6 → Step 7 → Step 8 → Step 9 → Step 10
```

Steps 1 and 2 can run in parallel (both use the existing cache). Step 3 waits for 1 and 2. Everything after Step 4 is sequential.

---

## Notebook vs. non-notebook grouping

### Notebook A — Steps 1–2 (parallel, cheap, existing cache)
- Robust-z sigma sweep
- OCSVM on reduced feature sets
- *Why together:* Both re-score the existing feature cache, take seconds to a minute each, and produce the inputs for Step 3.

### Notebook B — Step 3 (slow cache rebuild per window size)
- Window size sweep (15, 30, 60, 129, 257)
- *Why separate:* Each window size rebuilds the feature cache (~1–2 min each), and it depends on the model/feature choice from Steps 1–2.

### Notebook C — Steps 4–5 (compare then freeze)
- Head-to-head comparison table
- Freeze model + threshold + window size + feature set (+ metadata sidecar decision)
- *Why together:* The freeze decision is made directly from the comparison output.

### Notebook D — Step 7 (single evaluation on test data)
- Run frozen model once on `datasets/clean/3nov/test/`
- *Why separate:* Touches the held-out test recording exactly once, after the model is frozen.

### Non-notebook steps (unchanged, executed outside notebooks)
- **Step 6:** Docs edit (`docs/decisions.md` or `docs/modeling-results.md`) — record ovs1 Option A decision.
- **Step 8:** Docs edit (`docs/modeling-results.md`) — record final test numbers.
- **Step 9:** Source code changes under `src/horus_ai/` (move helpers into `evaluation/` and `tracking/mlflow_utils.py`).
- **Step 10:** Terminal commands (`uv build`, `uv sync --no-editable`, `uv run pytest`).

---

## Open questions carried forward
- Whether to keep the step detector as a second opinion alongside the frozen ML model.
- Whether window size should become jump-size dependent (only if Step 3 shows a single size cannot serve all jumps).
- Final false-alarm target (currently 1 episode/hour/tower default).
