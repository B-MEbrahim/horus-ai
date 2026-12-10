# Dataset Pipeline Review Notes

**Purpose:** Record the current assessment of the offline dataset pipeline so it can be revisited before relying on training or evaluation results.

## Overall assessment

The pipeline is logically coherent as an initial offline workflow for an unsupervised anomaly detector:

1. Load and filter locked tower samples.
2. Align recordings onto shared timestamps and refine row alignment.
3. Find continuous, gap-free stretches.
4. Split stretches chronologically before creating windows.
5. Build clean feature windows for training.
6. Create synthetic attack scenarios for validation and test.

The time-based split and the rule preventing windows from crossing gaps or split boundaries are sound choices. The approach is plausible, but several assumptions need validation before treating results as reliable.

## Risks and questions to investigate

### 1. Sampling cadence is assumed, not verified

Feature configuration assumes 8 Hz. The pipeline uses timestamps for alignment and gap detection, but does not appear to validate that observed sampling cadence matches `sample_rate_hz`. If cadence differs or varies, configured window duration, stride timing, and time-based metrics may be inaccurate.

**Follow-up:** Measure timestamp deltas for each input and validate them against the configured rate; either reject incompatible recordings or derive timing settings from observed cadence.

### 2. Correlation-based row refinement can alter peer comparisons

`refine_alignment()` shifts tower rows by up to five samples to maximize offset correlation, while the central reference timeline remains fixed. At 8 Hz, five rows can be a meaningful time displacement. This could correct a real phase mismatch, but it could also align unrelated variation or distort the measured relation between towers.

**Follow-up:** Log the selected shifts and correlations for each training run. Compare them with expected sampling/timing behavior and test whether model results are robust with refinement disabled or with a narrower shift limit.

### 3. Combined validation scenarios may affect debounce and false-alarm estimates

Validation runs for different attack/tower scenarios are concatenated, and their timestamps are adjusted to appear consecutive. Evaluation/debounce logic may therefore carry state across scenario boundaries as if they were one continuous stream. This can affect false-alarm episode counts and operating-point selection.

**Follow-up:** Evaluate scenarios independently or explicitly reset debounce state at each boundary. Ensure the false-alarm exposure calculation reflects the actual amount of normal data without unintended scenario-boundary effects.

### 4. Windows overlap heavily

With a 30-sample window and stride 1 at 8 Hz, each neighboring pair shares 29 samples. This can be appropriate for frequent streaming decisions, but windows are highly correlated and are not independent examples. Debounce counts windows at the stride cadence (about 0.125 seconds), not at the full 3.75-second window duration.

**Follow-up:** Interpret window counts and metrics accordingly. Confirm that stride and debounce settings match intended live alert timing, and consider reporting event-level metrics alongside window-level metrics.

### 5. Synthetic evaluation does not establish real-world generalization

The default workflow uses synthetic attacks on recordings drawn from the same underlying capture, with time-based held-out portions. This tests temporal holdout on those recordings, not generalization to real attacks, new recording sessions, other networks, or changed tower conditions.

**Follow-up:** Add evaluation on independent recording sessions and, when available, labeled real attack data. Keep those data held out from fitting and threshold selection.

### 6. A pooled detector may be sensitive to tower-specific baselines

Training windows for all target towers are pooled into one detector. If towers have systematically different normal offset, frequency, or path-delay distributions, the detector may learn tower-specific patterns or flag a naturally unusual tower.

**Follow-up:** Review normal feature distributions and error rates by tower. If baseline differences matter, evaluate per-tower models or a normalization strategy.

## Recommended review order

1. Verify observed sample cadence against configured `sample_rate_hz`.
2. Inspect and validate correlation-refinement shifts.
3. Check validation scenario boundaries and debounce/false-alarm accounting.
4. Confirm stride/debounce timing is appropriate for the intended streaming behavior.
5. Test across independent recordings and inspect performance per tower.

## Scope note

These are code/design review observations, not the result of a fresh end-to-end experiment. Revisit them after running the pipeline on representative recordings and comparing the resulting splits, shifts, windows, and reports.
