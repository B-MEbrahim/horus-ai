"""Offline detector training and artifact creation."""

from .prepare import (
    AlignedRecording,
    PreparedTrainingData,
    TrainingConfig,
    WindowRun,
    load_aligned_recording,
    prepare_training_data,
)
from .train import (
    FittedDetector,
    TrainingResult,
    fit_detector,
    load_training_artifact,
    metadata_path_for,
    train,
)

__all__ = [
    "AlignedRecording",
    "FittedDetector",
    "PreparedTrainingData",
    "TrainingConfig",
    "TrainingResult",
    "WindowRun",
    "fit_detector",
    "load_aligned_recording",
    "load_training_artifact",
    "metadata_path_for",
    "prepare_training_data",
    "train",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    prepare_names = {
        "AlignedRecording",
        "PreparedTrainingData",
        "TrainingConfig",
        "WindowRun",
        "load_aligned_recording",
        "prepare_training_data",
    }
    module_name = ".prepare" if name in prepare_names else ".train"
    training_module = import_module(module_name, __name__)
    return getattr(training_module, name)
