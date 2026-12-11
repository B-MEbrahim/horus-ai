# Decisions and assumptions

Purpose: one place for what was agreed, what was decided and why, and what is still open. If a task would contradict an item here, stop and ask the owner before changing it.

**Status words:** *Confirmed* = agreed with the network team. *Decided* = chosen by the owner (the AI track). *Assumed* = working assumption, not verified. *Open* = not decided yet.

## 1. Confirmed with the network team

| Item | Status | Notes |
|---|---|---|
| Time-push attack hits **one tower only** | Confirmed | Other towers stay clean during an attack, so their window labels are all False. |
| `master_offset_ns` is measured **against the Grandmaster Clock** | Confirmed | Not against a local reference or between towers. |
| The data agent delivers samples from all towers **at the same moment** | Confirmed | Alignment still has to be checked in practice (see `docs/data-pipeline-and-features.md`). |
| Towers are simulated as Open vSwitches (OVS) running PTP | Confirmed | They moved from routers to OVS so PTP works. 4 towers: ovs1-4. |
| Data comes as one JSONL file per tower, recorded by one agent service per tower | Confirmed | The recordings contain **no attack annotations**. Attacks are injected on the AI side. |
| Delivered data: 3 h for train/validation, 3 h for test | Confirmed | Both are clean. |

## 2. Scope and goals (decided)

| Decision | Reason |
|---|---|
| Focus on **time-push attacks**, and for now only **sudden jump** | Limited time. Gradual drift comes later. |
| Goal is the **lowest detection delay** for jumps. The 1.5 µs 5G failure limit is ignored in the analysis. | Simplifies the question to "how fast and how small can we detect". |
| False-alarm budget: about **1 alarm episode per hour per tower** | No external reference exists. This is a default to be varied. |
| Evaluated jump sizes: 0.22, 0.35, 0.44, 0.66, 1.1, 2.2 ms (60 s long, 20 attacks per tower and size) | Chosen as multiples of the noise sigma (about 220 µs) so the choice is tied to the data. |
| Do not ask the network team to fix the noisy offsets | "This is what we have, we deal with it." |
| **Only the 3 h recordings are valid.** Older statistics were deleted. | They came from short recordings and caused confusion. |

## 3. Data, features and model design (decided)

| Decision | Reason |
|---|---|
| Window size **30 samples** (3.75 s). Stored in `features/config.py` only, and saved inside the model artifact. | 80 samples was judged too large. Training and serving must never disagree. Other sizes are to be tried later. |
| **15 features**: 11 per-tower + 4 `peer_delta` (own offset minus the median of the other towers). | Cross-tower features were pulled into semester 1 rather than semester 2. |
| A window is labelled attack if **any** sample in it is attacked. | Simple and conservative. |
| Attack injector: when the duration ends, the added offset and labels return to 0. | No lingering offset. |
| **One shared model** for all 4 towers. | Simpler, and more data per model. |
| Split data **by time**, never randomly. Train on clean data only. | Avoids leakage between neighbouring windows. |
| Scores: higher means more anomalous. | Evaluation code assumes this. |
| Threshold and debounce are chosen on **validation** data and reported on **test** data. | Avoids reporting results on the same data used to tune. |
| `BaseDetector` has no feature scaling. It keeps a `metadata_` dict that is saved with the model. | Serving reads window size and feature names from the artifact. |
| Models in order: `BaseDetector` → Isolation Forest → others (One-Class SVM, LSTM autoencoder, Extended Kalman Filter). | Candidate models. Isolation Forest first because it needs no labels. |
| Training split into `prepare.py` (data) and a separate fit script (model). | Keeps data preparation reusable across detectors. |
| **ovs1 natural noise episodes:** accept the alarms (Option A). False-alarm budget is met on clean data outside disturbances; alarms during ovs1 episodes are expected, logged separately, and **not** treated as attacks. No suppression rule, no threshold tuning to hide them, no excluding ovs1 from the shared model. | A real attack on ovs1 could coincide with a natural episode, so suppressing alarms there risks missing an attack. ovs1 is a valid target since the attack hits one tower only. |

## 4. Serving and engineering (decided)

| Decision | Reason |
|---|---|
| **REST (FastAPI)** for the model API in semester 1. Try **gRPC** in semester 2 and compare. | Short on time. The measured REST timing (about 3.5 ms per request with the placeholder detector) is the baseline for the comparison. |
| Python 3.12, `uv`, `src/horus_ai` layout, private GitHub repo. | |
| Docker image stays small. Training-only libraries (PyTorch) go in a separate `train` dependency group. | PyTorch is not needed for serving yet. |
| Log experiments with **MLflow**, and run model experiments in a separate notebook (`horus_modeling_experiments.ipynb`). | `tracking/mlflow_utils.py` exists but is still empty. |

## 5. Assumptions (not verified)

- Attacked-tower behavior in the real system looks like the injected jump (a clean constant offset on top of the natural noise).
- The natural noise of the recordings is representative of the final deployment.
- The Grandmaster Clock itself is trusted and not attacked.

## 6. Open questions

1. **Isolation Forest vs. simple detectors:** whether to keep the Isolation Forest, restrict its features, or use the step detector as the main method. See `docs/modeling-results.md`.
2. **Window size:** only 30 samples has been tried. Small jumps seem to need much longer windows.
3. **Gradual drift attack:** not studied yet.
4. **Final false-alarm target:** the 1 per hour per tower default is not final.
5. **Live integration:** the telemetry agent posts to `/ingest`, but the app exposes `/predict`.
6. **Topology question** raised by the network team (towers taking time from a base-station OVS versus directly from the Grandmaster Clock). It changes where the attack lands. No final answer is recorded here.
7. **Test recording:** no results from it are recorded yet.