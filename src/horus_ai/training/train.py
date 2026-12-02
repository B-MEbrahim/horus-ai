"""Fit, evaluate, and save a HORUS detector artifact."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from horus_ai.evaluation import (
    evaluate_run,
    select_operating_point,
    sweep,
    threshold_grid,
)
from horus_ai.features.window import ALL_FEATURE_NAMES, N_ALL_FEATURES
from horus_ai.models.base import BaseDetector
from horus_ai.models.isolation_forest import IsolationForestDetector
from horus_ai.training.prepare import (
    AlignedRecording,
    PreparedTrainingData,
    TrainingConfig,
    WindowRun,
    load_aligned_recording,
    prepare_training_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TOWER_FILENAMES: dict[int, str] = {
    0: "ovs1_20261115T133840Z_onehour.jsonl",
    1: "ovs2_20261115T133840Z_onehour.jsonl",
    2: "ovs3_20261115T133840Z_onehour.jsonl",
    3: "ovs4_20261115T133840Z_onehour.jsonl",
}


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


def metadata_path_for(artifact_path: str | Path) -> Path:
    """Return the JSON sidecar path for a detector artifact."""
    path = Path(artifact_path)
    return path.with_name(path.name + ".json")


def load_training_artifact(
    artifact_path: str | Path,
) -> tuple[BaseDetector, dict[str, Any]]:
    """Load a detector and its metadata sidecar."""
    path = Path(artifact_path)
    detector = BaseDetector.load(path)
    metadata = json.loads(metadata_path_for(path).read_text(encoding="utf-8"))
    return detector, metadata


def _write_artifact(
    detector: BaseDetector,
    artifact_path: Path,
    metadata: dict[str, Any],
) -> Path:
    detector.save(artifact_path)
    metadata_path = metadata_path_for(artifact_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata_path


def fit_detector(
    prepared: PreparedTrainingData,
    *,
    config: TrainingConfig,
    on_progress: Callable[[str], None] | None = None,
) -> FittedDetector:
    """Fit a detector and select/evaluate its validation operating point."""
    def report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    detector = IsolationForestDetector.from_config(config.detector)
    detector.fit(prepared.training_set.X)
    report("Fitting Isolation Forest")

    validation_scores = detector.score(prepared.validation_combined.X)
    threshold_candidates = threshold_grid(
        validation_scores,
        num=config.threshold_grid_size,
    )
    operating_rows = sweep(
        prepared.validation_combined.y,
        prepared.validation_combined.times_s,
        prepared.validation_combined.offsets_ns,
        config.feature.window_seconds,
        validation_scores,
        thresholds=threshold_candidates,
        n_values=config.debounce_values,
        stride_seconds=config.stride / config.feature.sample_rate_hz,
    )
    operating_point = select_operating_point(
        operating_rows,
        max_false_episodes_per_hour=config.false_alarm_budget_per_hour,
    )
    if operating_point is None:
        raise ValueError(
            "no validation operating point satisfies the false-alarm budget "
            f"of {config.false_alarm_budget_per_hour} episodes/hour"
        )

    detector.threshold_ = float(operating_point["threshold"])
    selected_n = int(operating_point["n_consecutive"])
    validation_report = evaluate_run(
        prepared.validation_combined.y,
        prepared.validation_combined.times_s,
        prepared.validation_combined.offsets_ns,
        config.feature.window_seconds,
        scores=validation_scores,
        threshold=detector.threshold_,
        n_consecutive=selected_n,
        stride_seconds=config.stride / config.feature.sample_rate_hz,
    )
    report("Selecting validation operating point")

    test_reports: dict[str, dict[str, Any]] = {}
    for key, run in prepared.test_runs.items():
        scores = detector.score(run.X)
        test_reports[key] = evaluate_run(
            run.y,
            run.times_s,
            run.offsets_ns,
            config.feature.window_seconds,
            scores=scores,
            threshold=detector.threshold_,
            n_consecutive=selected_n,
            stride_seconds=config.stride / config.feature.sample_rate_hz,
        ).to_dict()
    report("Evaluating held-out attack scenarios")

    return FittedDetector(
        detector=detector,
        n_consecutive=selected_n,
        validation_report=validation_report.to_dict(),
        test_reports=test_reports,
    )


def train(
    paths: Mapping[int, str | Path],
    output_path: str | Path,
    *,
    config: TrainingConfig | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> TrainingResult:
    """Prepare data, train, evaluate, and save one detector artifact."""
    def report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    config = TrainingConfig() if config is None else config
    prepared = prepare_training_data(
        paths,
        config=config,
        on_progress=report,
    )
    fitted = fit_detector(
        prepared,
        config=config,
        on_progress=report,
    )

    metadata = {
        "schema_version": 1,
        "detector": fitted.detector.name,
        "feature_names": list(ALL_FEATURE_NAMES),
        "n_features": N_ALL_FEATURES,
        "window_size": config.feature.window_size,
        "sample_rate_hz": config.feature.sample_rate_hz,
        "stride": config.stride,
        "tower_ids": list(prepared.recording.tower_ids),
        "threshold": fitted.detector.threshold_,
        "threshold_quantile": fitted.detector.threshold_quantile,
        "n_consecutive": fitted.n_consecutive,
        "operating_point": {
            "threshold": fitted.detector.threshold_,
            "n_consecutive": fitted.n_consecutive,
            "false_alarm_budget_per_hour": config.false_alarm_budget_per_hour,
        },
        "split": {
            "train_fraction": config.train_fraction,
            "validation_fraction": config.validation_fraction,
            "train_windows": int(len(prepared.training_set.X)),
            "validation_windows": int(len(prepared.validation_combined.X)),
            "test_windows": int(
                sum(len(run.X) for run in prepared.test_runs.values())
            ),
        },
        "config": config.model_dump(mode="json"),
        "validation_report": fitted.validation_report,
        "test_reports": fitted.test_reports,
    }

    artifact_path = Path(output_path)
    metadata_path = _write_artifact(
        fitted.detector,
        artifact_path,
        metadata,
    )
    report("Saving detector artifact")
    return TrainingResult(
        artifact_path=artifact_path,
        metadata_path=metadata_path,
        detector=fitted.detector,
        metadata=metadata,
        validation_report=fitted.validation_report,
        test_reports=fitted.test_reports,
    )


def _parse_tower_argument(value: str) -> tuple[int, Path]:
    try:
        tower_text, path_text = value.split("=", 1)
        tower = int(tower_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "tower must use the form TOWER=PATH"
        ) from exc
    return tower, Path(path_text)


def default_tower_paths(project_root: Path | None = None) -> dict[int, Path]:
    """Return the standard clean recording paths for towers 0 through 3."""
    root = (project_root or PROJECT_ROOT).resolve()
    cwd = Path.cwd().resolve()
    paths: dict[int, Path] = {}
    for tower, filename in DEFAULT_TOWER_FILENAMES.items():
        packaged = root / "datasets" / "clean" / "onehour" / filename
        cwd_relative = cwd / "datasets" / "clean"/ "onehour" / filename
        if packaged.is_file():
            paths[tower] = packaged
        elif cwd_relative.is_file():
            paths[tower] = cwd_relative
        else:
            paths[tower] = packaged
    return paths


def resolve_tower_paths(
    overrides: Sequence[tuple[int, Path]] | None = None,
    *,
    project_root: Path | None = None,
) -> dict[int, Path]:
    """Use default tower recordings, then apply any explicit overrides."""
    paths = default_tower_paths(project_root)
    for tower, path in overrides or []:
        paths[tower] = path
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )
    from rich.table import Table

    console = Console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tower",
        action="append",
        default=None,
        type=_parse_tower_argument,
        metavar="ID=PATH",
        help="override one default tower JSONL recording (repeatable)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/isolation_forest.joblib"),
        help="detector artifact path (default: artifacts/isolation_forest.joblib)",
    )
    args = parser.parse_args(argv)

    try:
        paths = resolve_tower_paths(args.tower)
        missing = [path for path in paths.values() if not path.is_file()]
        if missing:
            missing_text = "\n".join(f"- {path}" for path in missing)
            console.print(
                Panel(
                    f"[bold]Missing tower recordings:[/bold]\n{missing_text}",
                    title="[bold red]Training setup failed[/bold red]",
                    border_style="red",
                )
            )
            return 1

        sources = Table(
            title="Tower recordings",
            show_header=True,
            header_style="bold cyan",
        )
        sources.add_column("Tower", style="bold")
        sources.add_column("Recording")
        for tower in sorted(paths):
            sources.add_row(str(tower), str(paths[tower]))
        console.print(sources)

        progress_columns = (
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=40),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
        )
        with Progress(*progress_columns, console=console, transient=False) as progress:
            task = progress.add_task("[bold cyan]Preparing training job", total=7)

            def update_progress(message: str) -> None:
                progress.update(
                    task,
                    advance=1,
                    description=f"[bold cyan]{message}",
                )

            result = train(paths, args.output, on_progress=update_progress)
            progress.update(
                task,
                completed=7,
                description="[bold green]Training completed",
            )

        summary = Table(show_header=True, header_style="bold cyan")
        summary.add_column("Metric", style="bold")
        summary.add_column("Value")
        summary.add_row("Artifact", str(result.artifact_path))
        summary.add_row("Metadata", str(result.metadata_path))
        summary.add_row("Detector", result.metadata["detector"])
        summary.add_row("Tower count", str(len(result.metadata["tower_ids"])))
        summary.add_row("Window size", str(result.metadata["window_size"]))
        summary.add_row("Threshold", f"{result.metadata['threshold']:.6f}")
        summary.add_row("Debounce N", str(result.metadata["n_consecutive"]))
        summary.add_row(
            "Train windows",
            str(result.metadata["split"]["train_windows"]),
        )
        summary.add_row(
            "Validation windows",
            str(result.metadata["split"]["validation_windows"]),
        )
        summary.add_row(
            "Test windows",
            str(result.metadata["split"]["test_windows"]),
        )

        validation = result.validation_report
        false_alarm_rate = validation["false_alarms"]["episodes_per_hour"]
        protection = validation["lead_time"]["protection_rate"]
        protection_text = "N/A" if protection is None else f"{protection:.1%}"
        summary.add_row(
            "Validation false alarms/hour",
            f"{false_alarm_rate:.3f}",
        )
        summary.add_row("Validation in-time protection", protection_text)

        console.print(
            Panel(
                summary,
                title="[bold green]HORUS Training Summary[/bold green]",
                border_style="green",
            )
        )
        return 0
    except Exception as exc:
        console.print(
            Panel(
                f"[bold red]{type(exc).__name__}[/bold red]: {exc}",
                title="[bold red]Training failed[/bold red]",
                border_style="red",
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
