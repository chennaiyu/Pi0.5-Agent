# 系统架构

```text
Natural Language Client
        |
Task API / task_manager_node
        |
Agent Orchestrator (typed state machine)
   |        |          |          |
Parser  SearchPlan  Recovery  Audit/Event Log
   |        |          |
pi0.5 adapter   Navigation adapter ---- Nav2/vendor driver
                    |
             Observation coordinator ---- Camera driver
                    |
             VisionProvider ---- detector/segmenter
                    |
             World model / target memory

Future: manipulation planner -> MoveIt2/ros2_control -> dual-arm motor driver
```

## Package boundaries

- `pi05_agent_core`: domain models, state machine, policies, interfaces; no ROS imports where practical.
- `pi05_agent_ros`: ROS 2 nodes, Action/service/topic adapters and parameter handling.
- `pi05_agent_perception`: camera synchronization, vision provider implementations, target verification.
- `pi05_agent_navigation`: search candidate generation and Nav2 adapter.
- `pi05_agent_runtime`: pi0.5 runtime adapter, model metadata, resource and timeout policy.
- `pi05_agent_bringup`: launch/config for sim and real robot.

The initial skeleton keeps these as modules so they can become separate ROS packages without changing domain contracts.

## Reliability rules

1. Every task has `task_id`, creation time, deadline, cancellation token and idempotency key.
2. ROS callbacks never perform unbounded model inference; use worker executors/queues and deadlines.
3. A stale image cannot verify a current target; timestamps and TF availability are mandatory.
4. Recovery actions are bounded and reason-coded.
5. State transitions are persisted as events, enabling replay and postmortem analysis.
6. No actuator command is issued without an explicit capability and safety policy.
