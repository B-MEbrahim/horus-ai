# HORUS AI track

## Project

HORUS detects GNSS/GPS **time-push spoofing** on simulated 5G towers. This repo is the AI part: it reads PTP timing telemetry from 4 tower Open vSwitches (OVS) and decides whether a tower's clock has been pushed away from the trusted Grandmaster Clock. The detector is served through a REST API (FastAPI) that the SDN controller calls.

Current focus: the **sudden-jump** attack only. Gradual drift comes later.

## Working style (important)

- The owner is an ECE student, strong in AI/ML, new to networking and to code assistants.
- Discuss the design and options **before writing code**. For anything non-trivial, propose a short plan and wait for approval.
- Work in small steps. Explain networking and signal terms in plain language the first time they appear.
- Never run long training or experiment sweeps, and never generate or overwrite files under the datasets folder, without asking first.
- After an experiment, propose an update to the matching file in `docs/`. Do not edit `docs/` without approval.
- Tests use small hand-made arrays. Every new module gets tests.

## Repository notes

- Python 3.12+ package in `src/horus_ai`; use `uv` for environment and project commands. `uv sync` installs the default `dev` and `train` groups; Docker deliberately omits them to keep the serving image small.
- Verification: `uv run pytest` (focused: `uv run pytest tests/test_<area>.py -q`), `uv build`, and `uv sync --no-editable` to check the built package and packaged YAML config. Tests use small inline data; they do not need recordings.
- Main flow: `data` loads/aligns tower recordings, `features` builds windows, `training` prepares and evaluates a detector, `api` serves streaming predictions, and `evaluation` defines offline metrics. Align towers before building peer features; offline windows must stay within continuous, gap-free stretches (`features.stretches.find_stretches`).
- Training data: use the four clean 3-hour recordings in `datasets/clean/3nov/train/`; the separate four clean 3-hour recordings in `datasets/clean/3nov/test/` are reserved for model testing. Datasets are git-ignored. The current training CLI still defaults to legacy one-hour files, so pass explicit, repeatable `--tower ID=PATH` arguments rather than relying on its defaults. The CLI currently splits its supplied recordings internally; verify any separate held-out-test workflow rather than assuming it consumes `datasets/clean/3nov/test/`. Training writes a `.joblib.json` metadata sidecar with feature order and operating-point settings; keep model and serving feature/window configuration compatible.
- Evaluation expects higher scores to mean more anomalous (invert sklearn `IsolationForest.score_samples`). Select threshold/debounce on validation data and report the chosen setting on held-out test data, not the same sweep data.
- The telemetry agent's live mode posts batches to `/ingest`, but the FastAPI app exposes `/predict`; the live integration is unfinished and is not an end-to-end deployment path.

## Data facts and rules

- Recordings are one JSONL file per tower. Only rows with `kind=sample`, `servo_state=s2` (locked) and a non-empty `gm_identity` are measurements. `kind=event` rows are not.
- The main signal is `master_offset_ns`, measured against the Grandmaster Clock. Sample rate is 8 Hz (one sample every 0.125 s).
- `ts_mono` is NOT a common clock across towers. Use `ts_wall` or the repo alignment, and re-check the lag between towers after any change (correlation across towers should peak at lag 0).
- The valid clean recordings are the 3-hour training set in `datasets/clean/3nov/train/` and separate 3-hour test set in `datasets/clean/3nov/test/`. Ignore statistics from older, shorter recordings; recompute results when these recordings change.
- Assumptions confirmed with the network team: the attack hits **one tower only**, and towers deliver samples at the same moment (aligned).
- Tower ovs1 has a few natural noise episodes (large spikes with alternating sign). They are not attacks. Do not mark them as attacks and do not tune thresholds to hide them.

## Rules that must not be broken

- `window_size` (30 samples) lives in one place, `features/config.py`. Training saves it in the model artifact and the service reads it from there. Never hard-code it elsewhere.
- One shared model serves all 4 towers.
- A window is labelled as attack if any sample inside it is attacked.
- When the attack's duration ends, the injected offset and labels both return to 0.
- Keep the serving image small: training-only libraries (for example PyTorch) stay in the `train` dependency group.
- Model API is REST (FastAPI) for semester 1. gRPC is a semester 2 experiment, so keep the REST timing measurement as the baseline for that comparison.

## Where the knowledge lives (read before working on that area)

| If you are working on | Read first |
|---|---|
| Data loading, alignment, windows, and features | `docs/data-pipeline-and-features.md` (planned); see `docs/dataset-pipeline-review.md` meanwhile |
| Noise levels, natural steps, and detectable jump sizes | `docs/offset-statistics.md` (planned) |
| Model results, baselines, and open problems | `docs/modeling-results.md` (planned) |
| Project decisions and network-team confirmations | `docs/decisions.md` (planned); see `docs/design-decisions.md` meanwhile |
| Telemetry-agent installation | `docs/agent-install.md` |
| Experiment notes | `docs/experiments-log.md` (currently empty) |

Numbers in future or existing notes apply only to the recordings they name. Verify them against the valid datasets and recompute results if recordings change.