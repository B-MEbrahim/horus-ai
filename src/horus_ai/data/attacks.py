import numpy as np
from horus_ai.data.config import AttackConfig
from dataclasses import dataclass


def _active_mask(t_s: np.ndarray, cfg: AttackConfig) -> np.ndarray:
    """True for every sample where the attack is switched on."""
    active = t_s >= cfg.start_s
    if cfg.duration_s is not None:
        active &= t_s < cfg.start_s + cfg.duration_s
    return active


def sudden_jump(t_s: np.ndarray, cfg: AttackConfig) -> tuple[np.ndarray, np.ndarray]:
    """Offset added by a sudden jump, plus 0/1 labels (1 = attack active)."""
    t_s = np.asarray(t_s, dtype=float)
    active = _active_mask(t_s, cfg)
    added_ns = np.where(active, cfg.jump_ns, 0.0)
    return added_ns, active.astype(int)


def gradual_drift(t_s: np.ndarray, cfg: AttackConfig) -> tuple[np.ndarray, np.ndarray]:
    """Offset added by a slow ramp, plus 0/1 labels (1 = attack active)."""
    t_s = np.asarray(t_s, dtype=float)
    active = _active_mask(t_s, cfg)
    ramp_ns = cfg.push_rate_ns_per_s * (t_s - cfg.start_s)
    added_ns = np.where(active, ramp_ns, 0.0)
    return added_ns, active.astype(int)


@dataclass(frozen=True)
class AttackResult:
    offsets_ns: np.ndarray  # clean offsets + the attack
    labels: np.ndarray      # 0 = clean, 1 = attack active
    added_ns: np.ndarray    # what the attack added (handy for plots/debugging)


_ATTACKS = {"sudden_jump": sudden_jump, "gradual_drift": gradual_drift}


def inject_attack(offsets_ns, t_s, cfg: AttackConfig) -> AttackResult:
    """Apply the configured attack to ONE tower's offset series."""
    offsets_ns = np.asarray(offsets_ns, dtype=float)
    t_s = np.asarray(t_s, dtype=float)
    if offsets_ns.ndim != 1 or offsets_ns.shape != t_s.shape:
        raise ValueError("offsets_ns and t_s must be 1-D arrays of the same length")

    if not cfg.enabled:
        zeros = np.zeros_like(offsets_ns)
        return AttackResult(offsets_ns.copy(), zeros.astype(int), zeros)

    added_ns, labels = _ATTACKS[cfg.attack_type](t_s, cfg)
    return AttackResult(offsets_ns + added_ns, labels, added_ns)


def inject_attack_towers(series: dict, cfg: AttackConfig) -> dict:
    """series: {tower_index: (t_s, offsets_ns)} -> {tower_index: AttackResult}.

    Towers not in cfg.affected_towers come back unchanged with all-zero labels.
    """
    unknown = set(cfg.affected_towers) - set(series)
    if unknown:
        raise ValueError(f"affected_towers not found in data: {sorted(unknown)}")

    clean_cfg = cfg.model_copy(update={"enabled": False})
    return {
        tower: inject_attack(
            offsets, t_s, cfg if tower in cfg.affected_towers else clean_cfg
        )
        for tower, (t_s, offsets) in series.items()
    }

# ---------------------------------------------------------------------------
# Several attacks of the same kind on ONE tower (for evaluation)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScheduledAttacks:
    offsets_ns: np.ndarray  # clean offsets + all the attacks
    labels: np.ndarray      # 0 = clean, 1 = an attack is active
    event_id: np.ndarray    # 0 = clean, k = the k-th attack (for per-attack scoring)
    events: list            # one dict per attack: event, start_s, end_s, jump_ns


def pick_starts(t_s, n_attacks, duration_s, min_gap_s=120.0, forbidden=(), rng=None,
                max_tries=100_000):
    """Random, non-overlapping attack start times.

    Every attack stays at least `min_gap_s` away from the others, from the edges of
    the recording and from the `forbidden` (start_s, end_s) windows (e.g. natural episodes).
    """
    rng = np.random.default_rng() if rng is None else rng
    t_s = np.asarray(t_s, dtype=float)
    lo, hi = t_s[0] + min_gap_s, t_s[-1] - duration_s - min_gap_s
    if hi <= lo:
        raise ValueError("recording too short for this duration_s / min_gap_s")
    taken = [(float(a), float(b)) for a, b in forbidden]
    starts = []
    for _ in range(max_tries):
        if len(starts) == n_attacks:
            break
        s = float(rng.uniform(lo, hi))
        lo_w, hi_w = s - min_gap_s, s + duration_s + min_gap_s
        if all(hi_w <= a or lo_w >= b for a, b in taken):
            starts.append(s)
            taken.append((s, s + duration_s))
    if len(starts) < n_attacks:
        raise ValueError(f"only fitted {len(starts)} of {n_attacks} attacks; "
                         "lower n_attacks or min_gap_s")
    return np.sort(starts)


def inject_schedule(offsets_ns, t_s, cfg: AttackConfig, starts_s, signs=None) -> ScheduledAttacks:
    """Apply the attack in `cfg` once per start time in `starts_s` to ONE tower's series.

    Reuses inject_attack, so the shape comes from cfg (jump_ns, duration_s, ...).
    `signs` (optional, +1 / -1 per attack) flips the direction of single attacks.
    Attacks must not overlap (pick_starts guarantees that).
    """
    if cfg.duration_s is None:
        raise ValueError("cfg.duration_s must be set so each attack has an end")
    offsets_ns = np.asarray(offsets_ns, dtype=float)
    t_s = np.asarray(t_s, dtype=float)
    starts_s = np.sort(np.asarray(starts_s, dtype=float))
    if np.any(np.diff(starts_s) < cfg.duration_s):
        raise ValueError("attacks overlap: starts are closer than duration_s")
    signs = np.ones(len(starts_s)) if signs is None else np.asarray(signs, dtype=float)

    out = offsets_ns.copy()
    labels = np.zeros(len(t_s), dtype=int)
    event_id = np.zeros(len(t_s), dtype=int)
    events = []
    for i, (s, sg) in enumerate(zip(starts_s, signs), start=1):
        one = cfg.model_copy(update={"start_s": float(s), "jump_ns": float(cfg.jump_ns * sg)})
        res = inject_attack(offsets_ns, t_s, one)
        out += res.added_ns
        active = res.labels.astype(bool)
        labels[active] = 1
        event_id[active] = i
        events.append({"event": i, "start_s": float(s), "end_s": float(s + cfg.duration_s),
                       "jump_ns": float(one.jump_ns)})
    return ScheduledAttacks(out, labels, event_id, events)