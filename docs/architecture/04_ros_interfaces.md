# ROS 2 接口草案

消息包名建议为 `pi05_agent_msgs`，在接口冻结后单独生成 ROS 2 interface package。

## Action: `FindObject.action`

Goal:
- `string task_id`
- `string natural_language_goal`
- `string target_hint_json`
- `builtin_interfaces/Duration timeout`

Feedback:
- `string state`
- `float32 progress`
- `string current_location`
- `uint32 attempts`
- `string detail`

Result:
- `bool success`
- `string reason_code`
- `string[] observation_ids`
- `string result_json`

## Topics

- `/pi05_agent/events` (`TaskEvent`, transient local where useful): state transition and reason.
- `/pi05_agent/observations` (`TargetObservation`): target class, attributes, confidence, pose, frame, image timestamp.
- `/pi05_agent/diagnostics` (`diagnostic_msgs/DiagnosticArray`): health and resource status.

## Services

- `/pi05_agent/cancel_task`: cancel by task ID.
- `/pi05_agent/get_capabilities`: report available providers and actuator permissions.

Use standard `nav2_msgs/action/NavigateToPose` and `FollowWaypoints` behind the navigation adapter. Interface definitions must use explicit units, frame IDs, timestamps, confidence semantics and reason-code enums.
