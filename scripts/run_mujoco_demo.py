from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in (
    "pi05_agent_core",
    "pi05_agent_application",
    "pi05_agent_navigation",
    "pi05_agent_perception",
    "pi05_agent_runtime",
    "pi05_agent_sim",
):
    pkg_dir = str(REPO_ROOT / "src" / pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from pi05_agent_core.domain import TaskEvent, TaskFeedback, TaskRequest
from pi05_agent_sim.session import MuJoCoSession, build_mujoco_session


class ConsoleAuditSink:
    """Structured event sink logging task_id, state, and detail."""

    def __init__(self) -> None:
        self.events: list[TaskEvent] = []

    def append(self, event: object) -> None:
        if isinstance(event, TaskEvent):
            self.events.append(event)
            ts = event.at.strftime("%H:%M:%S")
            detail = f" | detail={event.detail}" if event.detail else ""
            print(f"[{ts}] task_id={event.task_id[:8]} state={event.state.value:<15}{detail}")


class ConsoleFeedbackSink:
    """Progress feedback sink aligned with ROS 2 Action Feedback."""

    def __init__(self, *, verbose: bool = False) -> None:
        self.items: list[TaskFeedback] = []
        self._verbose = verbose

    def publish(self, feedback: TaskFeedback) -> None:
        self.items.append(feedback)
        if self._verbose:
            pct = round(feedback.progress * 100)
            loc = f" loc={feedback.current_location}" if feedback.current_location else ""
            print(f"  [feedback] {pct:3d}% state={feedback.state.value}{loc} {feedback.detail}")


def _run_goal(session: MuJoCoSession, mode: str, goal: str) -> bool:
    session.navigator.visited.clear()
    request = TaskRequest(natural_language_goal=goal, timeout_s=session.default_timeout_s)

    if mode == "rua":
        run_res = session.rua_runner.run(request)
        res = run_res.task_result
        print("\n=== RUA ReAct Trace ===")
        for step in run_res.trace:
            print(f"  Step {step.step_index:02d} | Thought: {step.thought}")
            if step.tool_call is not None:
                print(f"           | Call   : {step.tool_call.name}({dict(step.tool_call.arguments)})")
            if step.tool_result is not None:
                print(
                    f"           | Result : ok={step.tool_result.success} "
                    f"({step.tool_result.latency_ms:.1f}ms) {dict(step.tool_result.output)}"
                )
        m = run_res.metrics
        print("\n=== RUA Task Result & Metrics ===")
        print(f"success={res.success} reason={res.reason.value} detail={res.detail}")
        print(f"visited_waypoints={session.navigator.visited}")
        print(
            f"metrics: steps={m.total_steps} tool_calls={m.tool_calls} policy_calls={m.policy_calls} "
            f"latency_ms={m.total_latency_ms:.1f} memory_hits={m.memory_hits} "
            f"memory_invalidations={m.memory_invalidations} recoveries={m.recoveries}"
        )
        return res.success

    res = session.orchestrator.execute(request)
    print("\n=== Task Result ===")
    print(f"success={res.success} reason={res.reason.value} detail={res.detail}")
    print(f"visited_waypoints={session.navigator.visited}")
    for obs in res.observations:
        print(
            f"  observation={obs.observation_id} label={obs.label} "
            f"conf={obs.confidence:.3f} pos=({obs.x:.2f}, {obs.y:.2f}, {obs.z:.2f}) "
            f"frame={obs.frame_id} attrs={dict(obs.attributes)}"
        )
    return res.success


def _parse_args() -> argparse.Namespace:
    cli = argparse.ArgumentParser(
        description="Run pi05_agent multi-task or RUA tool-calling autonomy in MuJoCo."
    )
    cli.add_argument("--goal", type=str, default="找红色杯子", help="Natural language instruction.")
    cli.add_argument("--mode", choices=["rua", "orchestrator"], default="rua", help="Execution engine.")
    cli.add_argument("--max-steps", type=int, default=24, help="Maximum ReAct steps in RUA mode.")
    cli.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "mujoco_sim.yaml")
    cli.add_argument("--detector", choices=["rgbd", "vlm", "yolo"], default=None)
    cli.add_argument("--allow-manipulation", action="store_true")
    cli.add_argument("--interactive", action="store_true")
    cli.add_argument("--show-capabilities", action="store_true")
    cli.add_argument("--show-feedback", action="store_true")
    cli.add_argument("--record", type=Path, default=None)
    cli.add_argument("--snapshot", type=Path, default=None)
    cli.add_argument("--viewer", action="store_true")
    cli.add_argument("--use-llm", action="store_true")
    cli.add_argument("--use-vlm", action="store_true")
    cli.add_argument("--runtime-url", type=str, default=None)
    return cli.parse_args()


def main() -> int:
    args = _parse_args()
    session = build_mujoco_session(
        args.config,
        events=ConsoleAuditSink(),
        feedback=ConsoleFeedbackSink(verbose=args.show_feedback),
        detector_override=args.detector,
        allow_manipulation=args.allow_manipulation,
        use_llm=args.use_llm,
        use_vlm=args.use_vlm,
        runtime_url=args.runtime_url,
        max_steps=args.max_steps,
        record_frames=args.record is not None,
        enable_viewer=args.viewer,
    )

    try:
        if args.show_capabilities:
            print("=== RUA Harness Capabilities ===")
            print(session.registry.get_capabilities())
            print("\nExposed JSON-Schema Tools:")
            for spec in session.registry.tool_specs:
                print(f"  - {spec.name}: {spec.description}")
            return 0

        if args.interactive:
            print(f"=== pi05_agent Interactive Session (mode={args.mode}) ===")
            print("Commands: natural language goal | 'memory' | 'capabilities' | 'quit'")
            while True:
                try:
                    line = input("\nGoal> ").strip()
                except EOFError:
                    break
                if not line or line.lower() in {"quit", "exit", "q"}:
                    break
                if line.lower() == "capabilities":
                    print(session.registry.get_capabilities())
                    continue
                if line.lower() == "memory":
                    print(session.scene_graph.summary())
                    continue
                _run_goal(session, args.mode, line)
            ok = True
        else:
            print(
                f"=== pi05_agent Demo (mode={args.mode}, detector={session.detector_mode}, "
                f"allow_manipulation={session.safety.allow_manipulation}) ==="
            )
            print(f"Goal: {args.goal}")
            ok = _run_goal(session, args.mode, args.goal)

        if args.record is not None:
            print(f"\nSaved simulation video to: {session.world.save_video(args.record).resolve()}")
        if args.snapshot is not None:
            print(f"Saved annotated snapshot to: {session.world.save_snapshot(args.snapshot).resolve()}")
        return 0 if ok else 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
