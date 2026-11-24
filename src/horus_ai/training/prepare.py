"""Prepare offline training, validation, and test feature windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from horus_ai.data.align import align_towers
from horus_ai.data.attacks import inject_attack
from horus_ai.data.config import AttackConfig
from horus_ai.data.loader import load_tower_frames
from horus_ai.features.config import FeatureConfig
from horus_ai.features.dataset import build_feature_matrix
from horus_ai.features.stretches import find_stretches
from horus_ai.features.training_set import TrainingSet, build_training_set
from horus_ai.configs import IsolationForestConfig


AttackType = Literal["sudden_jump", "gradual_drift"]


class TrainingConfig(BaseModel):
    """Configuration for one reproducible offline training run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: FeatureConfig = Field(default_factory=FeatureConfig)
    detector: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    stride: int = Field(default=1, ge=1)
    train_fraction: float = Field(default=0.5, gt=0, lt=1)
    validation_fraction: float = Field(default=0.2, gt=0, lt=1)
    align_tolerance_s: float = Field(default=0.15, gt=0)
    max_reused_frac: float = Field(default=0.01, ge=0, lt=1)
    max_gap_s: float = Field(default=0.2, gt=0)
    false_alarm_budget_per_hour: float = Field(default=1.0, ge=0)
    threshold_grid_size: int = Field(default=25, ge=2)
    debounce_values: tuple[int, ...] = (1, 2, 3, 5)
    attack: AttackConfig = Field(default_factory=AttackConfig)
    attack_types: tuple[AttackType, ...] = ("sudden_jump", "gradual_drift")
    attack_towers: tuple[int, ...] | None = None
    validation_attack_fraction: float = Field(default=0.5, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_split_and_debounce(self) -> "TrainingConfig":
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train_fraction + validation_fraction must be < 1")
        if not self.debounce_values:
            raise ValueError("debounce_values must not be empty")
        if any(value < 1 for value in self.debounce_values):
            raise ValueError("debounce_values must contain only positive integers")
        if len(set(self.debounce_values)) != len(self.debounce_values):
            raise ValueError("debounce_values must not contain duplicates")
        if not self.attack_types:
            raise ValueError("attack_types must not be empty")
        return self


@dataclass(frozen=True)
class AlignedRecording:
    """Numeric arrays extracted from one aligned recording."""

    timestamps_s: np.ndarray
    offsets_ns: np.ndarray
    freq_ppb: np.ndarray
    path_delay_ns: np.ndarray
    tower_ids: tuple[int, ...]


@dataclass(frozen=True)
class WindowRun:
    """Feature windows and ground truth for one evaluation scenario."""

    X: np.ndarray
    y: np.ndarray
    times_s: np.ndarray
    offsets_ns: np.ndarray


@dataclass(frozen=True)
class PreparedTrainingData:
    """Feature data prepared for fitting and evaluating a detector."""

    recording: AlignedRecording
    training_set: TrainingSet
    validation_combined: WindowRun
    test_runs: dict[str, WindowRun]


def load_aligned_recording(
    paths: Mapping[int, str | Path],
    *,
    tolerance_s: float = 0.15,
    max_reused_frac: float = 0.01,
) -> AlignedRecording:
    """Load tower files and convert their aligned frame to numeric arrays."""
    if len(paths) < 2:
        raise ValueError("at least two tower recordings are required")

    normalized_paths = {int(tower): Path(path) for tower, path in paths.items()}
    frames = load_tower_frames(normalized_paths)
    aligned = align_towers(
        frames,
        tolerance_s=tolerance_s,
        max_reused_frac=max_reused_frac,
    )
    tower_ids = tuple(sorted(frames))

    def columns(name: str) -> np.ndarray:
        return np.column_stack(
            [aligned[f"{name}_{tower}"].to_numpy(dtype=float) for tower in tower_ids]
        )

    timestamps_s = aligned["ts_mono"].to_numpy(dtype=float)
    timestamps_s = timestamps_s - timestamps_s[0]
    return AlignedRecording(
        timestamps_s=timestamps_s,
        offsets_ns=columns("offset_ns"),
        freq_ppb=columns("freq_ppb"),
        path_delay_ns=columns("path_delay_ns"),
        tower_ids=tower_ids,
    )


def _split_stretches(
    stretches: Sequence[tuple[int, int]],
    *,
    train_fraction: float,
    validation_fraction: float,
    window_size: int,
) -> dict[str, list[tuple[int, int]]]:
    """Split each continuous stretch in time without crossing its boundary."""
    result = {"train": [], "validation": [], "test": []}
    for start, end in stretches:
        length = end - start
        train_end = start + int(length * train_fraction)
        validation_end = start + int(length * (train_fraction + validation_fraction))
        pieces = {
            "train": (start, train_end),
            "validation": (train_end, validation_end),
            "test": (validation_end, end),
        }
        for name, piece in pieces.items():
            if piece[1] - piece[0] >= window_size:
                result[name].append(piece)

    missing = [name for name, pieces in result.items() if not pieces]
    if missing:
        raise ValueError(
            "recording does not contain enough continuous samples for: "
            + ", ".join(missing)
        )
    return result


def _build_window_run(
    recording: AlignedRecording,
    segments: Sequence[tuple[int, int]],
    *,
    offsets_ns: np.ndarray,
    attacked: np.ndarray,
    target: int,
    window_size: int,
    stride: int,
) -> WindowRun:
    """Build chronological windows for one target tower."""
    X_parts, y_parts, times_parts, offset_parts = [], [], [], []
    for start, end in segments:
        X, y = build_feature_matrix(
            offsets_ns[start:end],
            recording.freq_ppb[start:end],
            recording.path_delay_ns[start:end],
            target=target,
            labels=attacked[start:end, target],
            window_size=window_size,
            stride=stride,
        )
        if len(X) == 0:
            continue
        starts = np.arange(0, end - start - window_size + 1, stride)
        final_rows = starts + window_size - 1
        X_parts.append(X)
        y_parts.append(y)
        times_parts.append(recording.timestamps_s[start:end][final_rows])
        offset_parts.append(offsets_ns[start:end, target][final_rows])

    if not X_parts:
        raise ValueError(f"no usable windows for tower {target}")
    return WindowRun(
        X=np.vstack(X_parts),
        y=np.concatenate(y_parts),
        times_s=np.concatenate(times_parts),
        offsets_ns=np.concatenate(offset_parts),
    )


def _scenario_runs(
    recording: AlignedRecording,
    segments: Sequence[tuple[int, int]],
    *,
    config: TrainingConfig,
    attack_start_s: float,
) -> dict[str, WindowRun]:
    """Create one synthetic attack scenario for every type and target tower."""
    targets = (
        recording.tower_ids
        if config.attack_towers is None
        else tuple(config.attack_towers)
    )
    unknown = sorted(set(targets) - set(recording.tower_ids))
    if unknown:
        raise ValueError(f"attack_towers not found in recordings: {unknown}")

    runs = {}
    for attack_type in config.attack_types:
        for tower_id in targets:
            target = recording.tower_ids.index(tower_id)
            attack_config = config.attack.model_copy(
                update={
                    "enabled": True,
                    "attack_type": attack_type,
                    "start_s": float(attack_start_s),
                    "affected_towers": [tower_id],
                }
            )
            result = inject_attack(
                recording.offsets_ns[:, target],
                recording.timestamps_s,
                attack_config,
            )
            offsets = recording.offsets_ns.copy()
            offsets[:, target] = result.offsets_ns
            attacked = np.zeros_like(offsets, dtype=bool)
            attacked[:, target] = result.labels.astype(bool)
            key = f"{attack_type}:tower_{tower_id}"
            runs[key] = _build_window_run(
                recording,
                segments,
                offsets_ns=offsets,
                attacked=attacked,
                target=target,
                window_size=config.feature.window_size,
                stride=config.stride,
            )
    return runs


def _combine_runs(
    runs: Sequence[WindowRun],
    *,
    stride_seconds: float,
) -> WindowRun:
    """Concatenate runs while keeping their timestamps strictly increasing."""
    if not runs:
        raise ValueError("at least one window run is required")

    times_parts = []
    previous_end = None
    for run in runs:
        times = run.times_s.copy()
        if previous_end is not None:
            times += previous_end + stride_seconds - times[0]
        previous_end = float(times[-1])
        times_parts.append(times)
    return WindowRun(
        X=np.vstack([run.X for run in runs]),
        y=np.concatenate([run.y for run in runs]),
        times_s=np.concatenate(times_parts),
        offsets_ns=np.concatenate([run.offsets_ns for run in runs]),
    )


def _split_bounds(
    recording: AlignedRecording,
    segments: Sequence[tuple[int, int]],
) -> tuple[float, float]:
    return (
        float(recording.timestamps_s[segments[0][0]]),
        float(recording.timestamps_s[segments[-1][1] - 1]),
    )


def prepare_training_data(
    paths: Mapping[int, str | Path],
    *,
    config: TrainingConfig,
    on_progress: Callable[[str], None] | None = None,
) -> PreparedTrainingData:
    """Load recordings and prepare all feature matrices for one training run."""
    def report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    recording = load_aligned_recording(
        paths,
        tolerance_s=config.align_tolerance_s,
        max_reused_frac=config.max_reused_frac,
    )
    report("Loading and aligning tower recordings")

    stretches = find_stretches(
        recording.timestamps_s,
        min_length=config.feature.window_size,
        max_gap_s=config.max_gap_s,
    )
    report("Finding gap-free locked stretches")
    splits = _split_stretches(
        stretches,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        window_size=config.feature.window_size,
    )

    clean_attacked = np.zeros_like(recording.offsets_ns, dtype=bool)
    train_locked = np.zeros_like(recording.offsets_ns, dtype=bool)
    for start, end in splits["train"]:
        train_locked[start:end] = True
    training_set = build_training_set(
        recording.offsets_ns,
        recording.freq_ppb,
        recording.path_delay_ns,
        train_locked,
        clean_attacked,
        window_size=config.feature.window_size,
        stride=config.stride,
        timestamps_s=recording.timestamps_s,
        max_gap_s=config.max_gap_s,
    )
    if len(training_set.X) == 0:
        raise ValueError("training split produced no usable feature windows")
    report("Building clean training windows")

    validation_start, validation_end = _split_bounds(
        recording, splits["validation"]
    )
    validation_attack_start = validation_start + (
        validation_end - validation_start
    ) * config.validation_attack_fraction
    validation_runs = _scenario_runs(
        recording,
        splits["validation"],
        config=config,
        attack_start_s=validation_attack_start,
    )
    validation_combined = _combine_runs(
        list(validation_runs.values()),
        stride_seconds=config.stride / config.feature.sample_rate_hz,
    )

    test_start, _ = _split_bounds(recording, splits["test"])
    test_runs = _scenario_runs(
        recording,
        splits["test"],
        config=config,
        attack_start_s=test_start,
    )
    return PreparedTrainingData(
        recording=recording,
        training_set=training_set,
        validation_combined=validation_combined,
        test_runs=test_runs,
    )
