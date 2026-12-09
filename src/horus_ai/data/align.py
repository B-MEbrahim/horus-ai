"""Line up the towers' samples so every row is one moment for all towers."""
import numpy as np
import pandas as pd

VALUE_COLUMNS = ["offset_ns", "freq_ppb", "path_delay_ns"]


def align_towers(
    frames: dict[int, pd.DataFrame],
    reference: int | None = None,
    tolerance_s: float = 0.15,
    max_reused_frac: float = 0.01,
) -> pd.DataFrame:
    """Match every tower's samples to the reference tower's timeline.

    All towers sample at the same rate but start at their own phase, so for
    each reference timestamp we take the NEAREST sample of every tower
    (within tolerance_s). Moments where any tower has no match are dropped.

    Columns: ts_mono (reference time) and, for each tower k: ts_mono_k,
    offset_ns_k, freq_ppb_k, path_delay_ns_k.
    out.attrs["reused"]  = {tower: samples matched more than once}
    out.attrs["dropped"] = moments dropped for lack of a match
    """
    towers = sorted(frames)
    ref = towers[0] if reference is None else reference
    if ref not in frames:
        raise ValueError(f"reference tower {ref} is not in frames")

    # only the time range that every tower covers
    start = max(f["ts_mono"].iloc[0] for f in frames.values())
    end = min(f["ts_mono"].iloc[-1] for f in frames.values())
    if start >= end:
        raise ValueError("towers have no common time range")

    ref_t = frames[ref]["ts_mono"]
    out = pd.DataFrame({"ts_mono": ref_t[(ref_t >= start) & (ref_t <= end)].to_numpy()})

    reused = {}
    for k in towers:
        cols = ["ts_mono", *VALUE_COLUMNS]
        other = frames[k][cols].rename(columns={c: f"{c}_{k}" for c in cols})
        other[f"_row_{k}"] = np.arange(len(other))
        out = pd.merge_asof(
            out, other, left_on="ts_mono", right_on=f"ts_mono_{k}",
            direction="nearest", tolerance=tolerance_s,
        )
        reused[k] = int(out[f"_row_{k}"].dropna().duplicated().sum())
        if reused[k] > max_reused_frac * len(out):
            raise ValueError(
                f"tower {k}: {reused[k]} samples matched more than once "
                f"(limit {max_reused_frac:.1%} of {len(out)} moments); "
                "the towers may not share a sampling rate"
            )

    n_before = len(out)
    out = out.drop(columns=[f"_row_{k}" for k in towers]).dropna().reset_index(drop=True)
    out.attrs["reused"] = reused
    out.attrs["dropped"] = n_before - len(out)
    return out


def refine_alignment(aligned, tower_ids, *, max_lag=5, min_corr=0.5):
    """Shift whole towers by a few rows so their shared noise lines up (peak correlation at lag 0)."""
    def clip(x):
        m = np.median(x); s = 1.4826 * np.median(np.abs(x - m))
        return np.clip(x, m - 6 * s, m + 6 * s)

    ref_id, n = tower_ids[0], len(aligned)
    ref = clip(aligned[f"offset_ns_{ref_id}"].to_numpy(dtype=float))
    shifts = {ref_id: 0}
    for t in tower_ids[1:]:
        x = clip(aligned[f"offset_ns_{t}"].to_numpy(dtype=float))
        best_lag, best_r = 0, -1.0
        for lag in range(-max_lag, max_lag + 1):          # compares x[t + lag] with ref[t]
            u, v = (ref[:n - lag], x[lag:]) if lag >= 0 else (ref[-lag:], x[:n + lag])
            r = np.corrcoef(u, v)[0, 1]
            if r > best_r:
                best_lag, best_r = lag, r
        if best_r < min_corr:
            raise ValueError(f"tower {t}: best correlation with tower {ref_id} is only {best_r:.2f}; cannot align")
        shifts[t] = best_lag

    out = aligned.copy()
    for t, s in shifts.items():
        if s:
            for col in [c for c in out.columns if c.endswith(f"_{t}")]:
                out[col] = out[col].shift(-s)              # new[t] = old[t + s]
    lo = max(0, -min(shifts.values()))
    hi = n - max(0, max(shifts.values()))
    res = out.iloc[lo:hi].reset_index(drop=True)
    res.attrs["row_shifts"] = shifts
    return res