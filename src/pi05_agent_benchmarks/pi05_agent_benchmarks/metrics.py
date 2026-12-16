from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeRecord:
    """Single standardized benchmark episode record written to results/*.jsonl."""

    episode_id: str
    benchmark: str
    method: str
    perturbation: str
    alpha: float
    success: bool
    subgoal_progress: float
    false_positive: bool = False
    false_alarm: bool = False
    missed_failure: bool = False
    recovery_triggered: bool = False
    recovery_succeeded: bool = False
    steps: int = 0
    tool_calls: int = 0
    vlm_calls: int = 0
    latency_ms: float = 0.0
    attribution: str = "NONE"
    max_risk_score: float = 0.0
    trigger_step: int | None = None
    episode_horizon: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeRecord:
        raw_trig_step = data.get("trigger_step")
        trig_step = int(raw_trig_step) if raw_trig_step is not None else None
        return cls(
            episode_id=str(data["episode_id"]),
            benchmark=str(data["benchmark"]),
            method=str(data["method"]),
            perturbation=str(data.get("perturbation", "nominal")),
            alpha=float(data.get("alpha", 0.05)),
            success=bool(data["success"]),
            subgoal_progress=float(data.get("subgoal_progress", 1.0 if data["success"] else 0.0)),
            false_positive=bool(data.get("false_positive", False)),
            false_alarm=bool(data.get("false_alarm", False)),
            missed_failure=bool(data.get("missed_failure", False)),
            recovery_triggered=bool(data.get("recovery_triggered", False)),
            recovery_succeeded=bool(data.get("recovery_succeeded", False)),
            steps=int(data.get("steps", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            vlm_calls=int(data.get("vlm_calls", 0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            attribution=str(data.get("attribution", "NONE")),
            max_risk_score=float(data.get("max_risk_score", 0.0)),
            trigger_step=trig_step,
            episode_horizon=int(data.get("episode_horizon", 0)),
        )


@dataclass(frozen=True)
class DetectionMetrics:
    """SAFE / FAIL-Detect / Sentinel comparable runtime failure detection metrics."""

    method: str
    n_faulty: int
    n_nominal: int
    auroc: float
    tpr: float
    fpr: float
    balanced_accuracy: float
    avg_trigger_step: float
    avg_timeliness: float


@dataclass(frozen=True)
class AggregatedMetrics:
    """Publication-ready summary statistics aggregated across episodes for one method."""

    method: str
    episodes: int
    success_rate: float
    subgoal_rate: float
    fpr: float
    false_alarm_rate: float
    missed_failure_rate: float
    recovery_rate: float
    avg_steps: float
    avg_vlm_calls: float
    avg_latency_ms: float


class JSONLResultLogger:
    """Append-only JSONL logger storing per-episode traces and metrics for reproducibility."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def clear(self) -> None:
        if self._path.exists():
            self._path.unlink()

    def append(self, record: EpisodeRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def read_all(self) -> list[EpisodeRecord]:
        if not self._path.exists():
            return []
        records: list[EpisodeRecord] = []
        with self._path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(EpisodeRecord.from_dict(json.loads(stripped)))
        return records


def aggregate_by_method(records: Sequence[EpisodeRecord]) -> list[AggregatedMetrics]:
    """Group EpisodeRecords by method and compute paper-grade metrics."""
    grouped: dict[str, list[EpisodeRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.method, []).append(rec)

    summaries: list[AggregatedMetrics] = []
    for method, items in grouped.items():
        n = len(items)
        triggered = [r for r in items if r.recovery_triggered]
        rec_rate = (
            sum(1 for r in triggered if r.recovery_succeeded) / len(triggered)
            if triggered
            else 0.0
        )
        summaries.append(
            AggregatedMetrics(
                method=method,
                episodes=n,
                success_rate=round(sum(1 for r in items if r.success) / n, 4),
                subgoal_rate=round(sum(r.subgoal_progress for r in items) / n, 4),
                fpr=round(sum(1 for r in items if r.false_positive) / n, 4),
                false_alarm_rate=round(sum(1 for r in items if r.false_alarm) / n, 4),
                missed_failure_rate=round(sum(1 for r in items if r.missed_failure) / n, 4),
                recovery_rate=round(rec_rate, 4),
                avg_steps=round(sum(r.steps for r in items) / n, 2),
                avg_vlm_calls=round(sum(r.vlm_calls for r in items) / n, 2),
                avg_latency_ms=round(sum(r.latency_ms for r in items) / n, 1),
            )
        )
    return summaries


def compute_auroc(
    positive_scores: Sequence[float],
    negative_scores: Sequence[float],
) -> float:
    """Compute exact Mann-Whitney U AUROC with tie handling (0.5 if either class is empty)."""
    n_pos = len(positive_scores)
    n_neg = len(negative_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    wins = 0.0
    for pos in positive_scores:
        for neg in negative_scores:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return round(wins / float(n_pos * n_neg), 4)


def compute_detection_metrics(
    records: Sequence[EpisodeRecord],
    *,
    nominal_labels: frozenset[str] = frozenset({"none", "nominal", "clean"}),
) -> list[DetectionMetrics]:
    """Compute AUROC, TPR, FPR, Balanced Accuracy, and normalized Detection Timeliness per method."""
    grouped: dict[str, list[EpisodeRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.method, []).append(rec)

    out: list[DetectionMetrics] = []
    for method, items in grouped.items():
        nominal = [r for r in items if r.perturbation.lower() in nominal_labels]
        faulty = [r for r in items if r.perturbation.lower() not in nominal_labels]
        n_nom = len(nominal)
        n_flt = len(faulty)

        auroc = compute_auroc(
            [r.max_risk_score for r in faulty],
            [r.max_risk_score for r in nominal],
        )
        tpr = sum(1 for r in faulty if r.recovery_triggered) / n_flt if n_flt > 0 else 0.0
        fpr = sum(1 for r in nominal if r.recovery_triggered) / n_nom if n_nom > 0 else 0.0
        bal_acc = 0.5 * (tpr + (1.0 - fpr))

        detected_steps: list[int] = []
        timeliness_vals: list[float] = []
        for r in faulty:
            if r.recovery_triggered and r.trigger_step is not None:
                detected_steps.append(r.trigger_step)
                denom = max(1, r.episode_horizon or r.steps)
                timeliness_vals.append(min(1.0, max(0.0, r.trigger_step / float(denom))))

        avg_step = sum(detected_steps) / len(detected_steps) if detected_steps else 0.0
        avg_time = sum(timeliness_vals) / len(timeliness_vals) if timeliness_vals else 1.0
        out.append(
            DetectionMetrics(
                method=method,
                n_faulty=n_flt,
                n_nominal=n_nom,
                auroc=round(auroc, 4),
                tpr=round(tpr, 4),
                fpr=round(fpr, 4),
                balanced_accuracy=round(bal_acc, 4),
                avg_trigger_step=round(avg_step, 2),
                avg_timeliness=round(avg_time, 4),
            )
        )
    return out


def render_detection_markdown_table(metrics: Sequence[DetectionMetrics]) -> str:
    """Format runtime failure detection benchmark table (comparable to SAFE / FAIL-Detect / STAC)."""
    lines = [
        "| Method | N (Fault/Nom) | AUROC | TPR (%) | Nominal FPR (%) | Bal. Acc (%) | Avg Trig Step | Timeliness (lower=earlier) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m.method} | {m.n_faulty}/{m.n_nominal} | {m.auroc:.4f} | "
            f"{m.tpr * 100:.1f} | {m.fpr * 100:.1f} | {m.balanced_accuracy * 100:.1f} | "
            f"{m.avg_trigger_step:.1f} | {m.avg_timeliness:.3f} |"
        )
    return "\n".join(lines)


def render_markdown_table(metrics: Sequence[AggregatedMetrics]) -> str:
    """Format aggregated metrics as a publication-ready Markdown comparison/ablation table."""
    lines = [
        "| Method | N | SR (%) | Subgoal (%) | FPR (%) | False Alarm (%) | Missed Fail (%) | Recovery (%) | Avg Steps | VLM Calls | Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m.method} | {m.episodes} | {m.success_rate * 100:.1f} | {m.subgoal_rate * 100:.1f} | "
            f"{m.fpr * 100:.1f} | {m.false_alarm_rate * 100:.1f} | {m.missed_failure_rate * 100:.1f} | "
            f"{m.recovery_rate * 100:.1f} | {m.avg_steps:.2f} | {m.avg_vlm_calls:.2f} | {m.avg_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def render_calibration_plot(
    calibration_points: Sequence[tuple[float, float]],
    output_path: str | Path,
    *,
    title: str = "Conformal Risk Calibration (Empirical False Alarm vs Target alpha)",
) -> Path:
    """Render a clean PNG calibration plot (empirical risk vs nominal bound y = alpha) via Pillow."""
    from PIL import Image, ImageDraw

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 640, 420
    margin_l, margin_r, margin_t, margin_b = 70, 35, 50, 60
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    img = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    # Title & axes
    draw.text((margin_l, 16), title, fill=(25, 32, 42))
    x0, y0 = margin_l, height - margin_b
    x1, y1 = width - margin_r, margin_t
    draw.rectangle([(x0, y1), (x1, y0)], outline=(180, 188, 198), width=1)

    max_val = max([0.35] + [max(a, emp) * 1.15 for a, emp in calibration_points])

    def _to_px(ax: float, ay: float) -> tuple[int, int]:
        px = x0 + round((ax / max_val) * plot_w)
        py = y0 - round((ay / max_val) * plot_h)
        return px, py

    # Grid & ticks
    for tick_idx in range(6):
        val = max_val * tick_idx / 5.0
        px, _ = _to_px(val, 0.0)
        _, py = _to_px(0.0, val)
        draw.line([(px, y1), (px, y0)], fill=(232, 236, 240), width=1)
        draw.line([(x0, py), (x1, py)], fill=(232, 236, 240), width=1)
        draw.text((px - 12, y0 + 8), f"{val:.2f}", fill=(80, 90, 102))
        draw.text((16, py - 6), f"{val:.2f}", fill=(80, 90, 102))

    # Theoretical risk bound line y = alpha (dashed red)
    steps = 30
    for i in range(0, steps, 2):
        p_a = _to_px(max_val * i / steps, max_val * i / steps)
        p_b = _to_px(max_val * (i + 1) / steps, max_val * (i + 1) / steps)
        draw.line([p_a, p_b], fill=(215, 58, 73), width=2)

    # Empirical curve (blue)
    ordered = sorted(calibration_points, key=lambda item: item[0])
    pts = [_to_px(a, emp) for a, emp in ordered]
    if len(pts) >= 2:
        draw.line(pts, fill=(31, 119, 180), width=3)
    for (a, emp), (px, py) in zip(ordered, pts, strict=False):
        draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=(31, 119, 180), outline=(255, 255, 255))
        draw.text((px + 7, py - 14), f"({a:.2f}, {emp:.2f})", fill=(31, 70, 120))

    # Axis labels & legend
    draw.text((width // 2 - 70, height - 24), "Target Risk Level (alpha)", fill=(40, 48, 58))
    draw.text((12, margin_t - 18), "Empirical Rate", fill=(40, 48, 58))
    draw.rectangle([(x1 - 210, y1 + 10), (x1 - 10, y1 + 54)], fill=(255, 255, 255), outline=(190, 196, 204))
    draw.line([(x1 - 200, y1 + 24), (x1 - 175, y1 + 24)], fill=(215, 58, 73), width=2)
    draw.text((x1 - 168, y1 + 18), "Theoretical Bound y=alpha", fill=(50, 58, 68))
    draw.line([(x1 - 200, y1 + 42), (x1 - 175, y1 + 42)], fill=(31, 119, 180), width=3)
    draw.text((x1 - 168, y1 + 36), "Conformal Empirical Risk", fill=(50, 58, 68))

    img.save(str(path))
    return path
