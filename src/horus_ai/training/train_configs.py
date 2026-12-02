from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal, Any
import numpy as np
from pathlib import Path
from horus_ai.features.config import FeatureConfig
from horus_ai.configs import IsolationForestConfig
from horus_ai.data.config import AttackConfig
from horus_ai.features.training_set import TrainingSet
from horus_ai.models.base import BaseDetector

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
    attack_types: tuple[AttackType, ...] = ("sudden_jump",)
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


@dataclass(frozen=True)
class FittedDetector:
    """Detector and operating-point outputs before artifact serialization."""

    detector: BaseDetector
    n_consecutive: int
    validation_report: dict[str, Any]
    test_reports: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class TrainingResult:
    """Outputs from a completed training run."""

    artifact_path: Path
    metadata_path: Path
    detector: BaseDetector
    metadata: dict[str, Any]
    validation_report: dict[str, Any]
    test_reports: dict[str, dict[str, Any]]    