"""Unified benchmark adapters (LIBERO/RoboCasa) and paper-grade JSONL evaluation utilities."""

from .env_adapter import (
    EmbodiedEnvAdapter,
    EnvObservation,
    LiberoEnvAdapter,
    LiberoProEnvAdapter,
    RoboCasaEnvAdapter,
)
from .metrics import (
    AggregatedMetrics,
    DetectionMetrics,
    EpisodeRecord,
    JSONLResultLogger,
    aggregate_by_method,
    compute_auroc,
    compute_detection_metrics,
    render_calibration_plot,
    render_detection_markdown_table,
    render_markdown_table,
)

__all__ = [
    "AggregatedMetrics",
    "DetectionMetrics",
    "EmbodiedEnvAdapter",
    "EnvObservation",
    "EpisodeRecord",
    "JSONLResultLogger",
    "LiberoEnvAdapter",
    "LiberoProEnvAdapter",
    "RoboCasaEnvAdapter",
    "aggregate_by_method",
    "compute_auroc",
    "compute_detection_metrics",
    "render_calibration_plot",
    "render_detection_markdown_table",
    "render_markdown_table",
]
