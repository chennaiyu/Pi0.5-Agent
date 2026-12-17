from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping
from typing import Any


class TelemetryStore:
    """Thread-safe in-memory ring buffer powering the built-in ``/dashboard`` live telemetry UI."""

    def __init__(self, *, max_samples: int = 200, max_events: int = 60) -> None:
        self._lock = threading.Lock()
        self._samples: deque[dict[str, Any]] = deque(maxlen=max(10, max_samples))
        self._events: deque[dict[str, Any]] = deque(maxlen=max(10, max_events))
        self._total_requests: int = 0
        self._total_distills: int = 0
        self._total_rollbacks: int = 0
        self._latest_frame_b64: str = ""
        self._active_instruction: str = ""
        self._residual_beta: float = 0.0
        self._residual_delta: list[float] = [0.0, 0.0, 0.0]
        self._residual_scale: list[float] = [1.0, 1.0, 1.0]
        self._latest_attribution: str = "NONE"
        self._latest_conformal_score: float = 0.0
        self._latest_conformal_threshold: float = 1.0
        self._started_at: float = time.time()

    def record_inference(
        self,
        *,
        instruction: str,
        latency_ms: float,
        action_variance: float,
        visual_drift: float,
        image_b64: str = "",
        residual_beta: float = 0.0,
        residual_delta: list[float] | None = None,
        residual_scale: list[float] | None = None,
    ) -> None:
        """Record one System 1 inference tick from ``POST /v1/vla/act``."""
        with self._lock:
            self._total_requests += 1
            self._active_instruction = instruction
            self._residual_beta = round(float(residual_beta), 4)
            if residual_delta and len(residual_delta) >= 3:
                self._residual_delta = [round(float(v), 4) for v in residual_delta[:3]]
            elif residual_beta <= 0.0:
                self._residual_delta = [0.0, 0.0, 0.0]
            if residual_scale and len(residual_scale) >= 3:
                self._residual_scale = [round(float(v), 4) for v in residual_scale[:3]]
            elif residual_beta <= 0.0:
                self._residual_scale = [1.0, 1.0, 1.0]
            if image_b64:
                self._latest_frame_b64 = image_b64
            self._samples.append(
                {
                    "seq": self._total_requests,
                    "t": round(time.time() - self._started_at, 2),
                    "latency_ms": round(float(latency_ms), 2),
                    "action_variance": round(float(action_variance), 5),
                    "visual_drift": round(float(visual_drift), 5),
                    "conformal_score": round(self._latest_conformal_score, 4),
                    "threshold": round(self._latest_conformal_threshold, 4),
                    "residual_beta": self._residual_beta,
                }
            )

    def record_event(
        self,
        *,
        kind: str,
        summary: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a System 2 / conformal / distillation / rollback telemetry event."""
        data = dict(payload) if payload is not None else {}
        with self._lock:
            kind_up = kind.upper().strip() or "INFO"
            if kind_up == "DISTILL":
                self._total_distills += 1
            elif kind_up == "ROLLBACK":
                self._total_rollbacks += 1
            if "conformal_score" in data:
                self._latest_conformal_score = float(data["conformal_score"])
            if "threshold" in data:
                self._latest_conformal_threshold = float(data["threshold"])
            if "attribution" in data:
                self._latest_attribution = str(data["attribution"])
            if "instruction" in data and str(data["instruction"]).strip():
                self._active_instruction = str(data["instruction"]).strip()
            if "conformal_score" in data and self._samples:
                self._samples[-1]["conformal_score"] = round(self._latest_conformal_score, 4)
                self._samples[-1]["threshold"] = round(self._latest_conformal_threshold, 4)

            self._events.append(
                {
                    "t": round(time.time() - self._started_at, 2),
                    "kind": kind_up,
                    "summary": summary,
                    "payload": data,
                }
            )

    def snapshot(
        self,
        *,
        model_meta: Mapping[str, Any],
        residual_demos: int,
    ) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot for ``GET /v1/telemetry/state``."""
        with self._lock:
            samples = list(self._samples)
            avg_lat = (
                round(sum(s["latency_ms"] for s in samples) / len(samples), 1)
                if samples
                else 0.0
            )
            return {
                "uptime_s": round(time.time() - self._started_at, 1),
                "model": dict(model_meta),
                "stats": {
                    "total_requests": self._total_requests,
                    "avg_latency_ms": avg_lat,
                    "residual_demos": residual_demos,
                    "total_distills": self._total_distills,
                    "total_rollbacks": self._total_rollbacks,
                    "residual_beta": self._residual_beta,
                    "residual_delta": list(self._residual_delta),
                    "residual_scale": list(self._residual_scale),
                    "latest_attribution": self._latest_attribution,
                    "latest_score": round(self._latest_conformal_score, 4),
                    "latest_threshold": round(self._latest_conformal_threshold, 4),
                },
                "active_instruction": self._active_instruction,
                "latest_frame_b64": self._latest_frame_b64,
                "samples": samples[-120:],
                "events": list(self._events)[-25:][::-1],
            }


def render_dashboard_html() -> str:
    """Return a self-contained offline-ready HTML5 live robotics monitoring dashboard."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pi0.5-Agent — Live Runtime Guardrail Dashboard</title>
  <style>
    :root {
      --bg: #0b1120; --panel: #111827; --border: #1f2937;
      --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
      --ok: #10b981; --warn: #f59e0b; --err: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 18px;
    }
    header {
      display: flex; justify-content: space-between; align-items: center;
      border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 16px;
    }
    .title { font-size: 1.25rem; font-weight: 700; letter-spacing: 0.02em; }
    .subtitle { font-size: 0.85rem; color: var(--muted); margin-top: 2px; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
      border-radius: 999px; font-size: 0.8rem; font-weight: 600;
      background: #064e3b; color: #a7f3d0;
    }
    .grid {
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px;
    }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px 14px;
    }
    .label { font-size: 0.72rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.06em; }
    .value { font-size: 1.35rem; font-weight: 700; margin-top: 4px; color: var(--accent); }
    .subval { font-size: 0.78rem; color: var(--muted); margin-top: 3px; font-family: ui-monospace, monospace; }
    .main { display: grid; grid-template-columns: 320px 1fr; gap: 14px; margin-bottom: 14px; }
    .cam-box {
      width: 100%; aspect-ratio: 1 / 1; background: #030712; border-radius: 8px;
      display: flex; align-items: center; justify-content: center; overflow: hidden;
      border: 1px solid var(--border); margin-top: 8px; color: var(--muted); font-size: 0.82rem;
    }
    .cam-box img { width: 100%; height: 100%; object-fit: contain; }
    canvas { width: 100%; height: 280px; background: #030712; border-radius: 8px; margin-top: 8px; }
    .instr {
      background: #0f172a; border-left: 3px solid var(--accent); padding: 8px 10px;
      border-radius: 6px; font-family: ui-monospace, monospace; font-size: 0.85rem; margin-top: 8px;
    }
    .events { max-height: 220px; overflow-y: auto; margin-top: 8px; }
    .ev-row {
      display: flex; gap: 10px; align-items: baseline; padding: 6px 8px;
      border-bottom: 1px solid var(--border); font-size: 0.82rem;
    }
    .badge {
      font-size: 0.7rem; font-weight: 700; padding: 2px 7px; border-radius: 4px;
      min-width: 74px; text-align: center;
    }
    .b-DISTILL { background: #064e3b; color: #6ee7b7; }
    .b-ROLLBACK, .b-INTERRUPT { background: #7f1d1d; color: #fecaca; }
    .b-RUA_TOOL { background: #1e3a8a; color: #bfdbfe; }
    .b-RESET, .b-INFO { background: #374151; color: #d1d5db; }
    @media (max-width: 900px) {
      .grid { grid-template-columns: repeat(2, 1fr); }
      .main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">Pi0.5-Agent · Runtime Guardrail &amp; Recovery Telemetry</div>
      <div class="subtitle" id="modelLine">Connecting to VLA runtime server...</div>
    </div>
    <div class="pill" id="statusPill">● LIVE</div>
  </header>

  <section class="grid">
    <div class="card">
      <div class="label">System 1 Throughput</div>
      <div class="value" id="reqCount">0 req</div>
      <div class="subval" id="avgLat">Avg latency: 0.0 ms</div>
    </div>
    <div class="card">
      <div class="label">Conformal Risk Score</div>
      <div class="value" id="riskScore">0.000</div>
      <div class="subval" id="riskMeta">Threshold: 1.000 | Attr: NONE</div>
    </div>
    <div class="card">
      <div class="label">Affine Residual Adapter</div>
      <div class="value" id="resBeta">β = 0.00</div>
      <div class="subval" id="resVec">bias=[0,0,0] scale=[1,1,1]</div>
    </div>
    <div class="card">
      <div class="label">Online Adaptation Events</div>
      <div class="value" id="distillStats">0 / 0</div>
      <div class="subval">Distilled / Rolled Back</div>
    </div>
  </section>

  <section class="main">
    <div class="card">
      <div class="label">Live Camera Feed (agentview)</div>
      <div class="cam-box" id="camBox">Waiting for /v1/vla/act frame...</div>
      <div class="label" style="margin-top:10px;">Active VLA Instruction</div>
      <div class="instr" id="activeInstr">—</div>
    </div>
    <div class="card">
      <div class="label">Real-Time Conformal Score (Cyan) vs Threshold (Red) · Visual Drift (Amber) · Action Var (Green)</div>
      <canvas id="chart" width="900" height="280"></canvas>
    </div>
  </section>

  <section class="card">
    <div class="label">System 2 Tabletop RUA / Distillation / Rollback Event Stream</div>
    <div class="events" id="eventList">
      <div class="ev-row"><span class="badge b-INFO">READY</span><span>Server listening for closed-loop robot rollouts.</span></div>
    </div>
  </section>

  <script>
    function drawChart(samples) {
      const c = document.getElementById("chart");
      const ctx = c.getContext("2d");
      const W = c.width, H = c.height, pad = 28;
      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = "#1f2937"; ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = pad + (H - 2 * pad) * i / 4;
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke();
      }
      if (!samples || samples.length < 2) return;
      const maxY = Math.max(1.2, ...samples.map(s => Math.max(s.conformal_score || 0, s.threshold || 0, s.visual_drift || 0, (s.action_variance || 0) * 10)));
      const mapX = i => pad + (W - 2 * pad) * (i / Math.max(1, samples.length - 1));
      const mapY = v => H - pad - (H - 2 * pad) * Math.min(1, Math.max(0, v / maxY));
      const plot = (getter, color, dashed) => {
        ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2;
        if (dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        samples.forEach((s, i) => {
          const x = mapX(i), y = mapY(getter(s));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke(); ctx.restore();
      };
      plot(s => s.threshold || 1.0, "#ef4444", true);
      plot(s => s.visual_drift || 0, "#f59e0b", false);
      plot(s => (s.action_variance || 0) * 10, "#10b981", false);
      plot(s => s.conformal_score || 0, "#38bdf8", false);
    }

    async function poll() {
      try {
        const r = await fetch("/v1/telemetry/state");
        const d = await r.json();
        const m = d.model || {};
        document.getElementById("modelLine").textContent =
          `Backbone: ${m.backend || "?"} / ${m.model_name || "?"} (${m.device || "cpu"}) · H=${m.action_horizon || 0} · Uptime ${d.uptime_s}s`;
        const st = d.stats || {};
        document.getElementById("reqCount").textContent = `${st.total_requests || 0} req`;
        document.getElementById("avgLat").textContent = `Avg latency: ${st.avg_latency_ms || 0} ms`;
        document.getElementById("riskScore").textContent = Number(st.latest_score || 0).toFixed(3);
        document.getElementById("riskMeta").textContent = `Threshold: ${Number(st.latest_threshold || 1).toFixed(3)} | Attr: ${st.latest_attribution || "NONE"}`;
        document.getElementById("resBeta").textContent = `β = ${Number(st.residual_beta || 0).toFixed(2)}`;
        document.getElementById("resVec").textContent = `bias=${JSON.stringify(st.residual_delta || [0,0,0])} scale=${JSON.stringify(st.residual_scale || [1,1,1])}`;
        document.getElementById("distillStats").textContent = `${st.total_distills || 0} / ${st.total_rollbacks || 0}`;
        document.getElementById("activeInstr").textContent = d.active_instruction || "—";
        if (d.latest_frame_b64) {
          document.getElementById("camBox").innerHTML = `<img src="data:image/jpeg;base64,${d.latest_frame_b64}" alt="robot camera" />`;
        }
        drawChart(d.samples || []);
        const evEl = document.getElementById("eventList");
        if (d.events && d.events.length > 0) {
          evEl.innerHTML = d.events.map(ev => {
            const cls = "b-" + (["DISTILL","ROLLBACK","INTERRUPT","RUA_TOOL","RESET"].includes(ev.kind) ? ev.kind : "INFO");
            return `<div class="ev-row"><span class="badge ${cls}">${ev.kind}</span><span style="color:#9ca3af;min-width:52px;">t=${ev.t}s</span><span>${ev.summary}</span></div>`;
          }).join("");
        }
      } catch (_err) {
        document.getElementById("statusPill").textContent = "● OFFLINE";
        document.getElementById("statusPill").style.background = "#7f1d1d";
      }
    }
    poll();
    setInterval(poll, 500);
  </script>
</body>
</html>
"""
