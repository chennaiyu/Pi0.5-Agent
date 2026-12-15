# 当前接口与可实现任务清单

## 一、核心端口接口（`pi05_agent_core.ports`）

所有核心端口保持纯 Python、与 ROS 2 和具体模拟器解耦：

| 接口 | 职责 | 当前实现 |
| --- | --- | --- |
| `GoalParser` | 自然语言 → `TargetSpec`（标签、属性、位置提示） | `RuleBasedGoalParser`、`OpenAICompatibleGoalParser` |
| `IntentClassifier` | 自然语言 → `TaskType` 意图路由 | `RuleBasedIntentClassifier` |
| `SearchPlanner` | `TargetSpec` → 优先级排序并去重的候选路点 | `WaypointSearchPlanner` |
| `NavigationPort` | 驱动机器人底盘移动到指定路点 | `MuJoCoNavigationAdapter`、`Nav2NavigationAdapter`（ROS 2 占位） |
| `VisionPort` | 视觉扫描、检测与多帧验证 → `TargetObservation` | `MuJoCoVisionAdapter`（可插拔 `rgbd` / `vlm` / `yolo` 检测器） |
| `ManipulationPort` | Phase 2 抓取/操作执行接口（受 `SafetyPolicy` 门控） | `MuJoCoManipulationAdapter`（预抓取对准，后续可换真 IK / pi0.5） |
| `WorldMemoryPort` | 短期空间记忆（区域 + 3D 坐标 + TTL 过期） | `InMemoryWorldModel` |
| `EventSink` | 状态机迁移审计日志（`TaskEvent`） | `ConsoleAuditSink` |
| `FeedbackSink` | 实时进度反馈（对齐 ROS 2 `FindObject.action` Feedback） | `ConsoleFeedbackSink` |

## 二、ROS 2 接口契约（`pi05_agent_msgs`）

- Action：`FindObject.action`（Goal / Result / Feedback）
- Messages：`TargetObservation.msg`、`TaskEvent.msg`
- Services：`GetCapabilities.srv`（对应 `AgentOrchestrator.get_capabilities()`）、`CancelTask.srv`（对应 `AgentOrchestrator.cancel_task()`）

## 三、当前可实现的 4 类任务（通过 `AgentOrchestrator` 自动路由）

1. **视觉寻物（`FIND_OBJECT`）**：如 `"找红色杯子"`、`"去书房找绿苹果"`
   - 支持空间记忆加速（先去记忆位置现场复核）、同色干扰物 3D 形状过滤、2 帧时空一致性确认。
2. **定点导航（`NAVIGATE_TO_ZONE`）**：如 `"去书房"`、`"go to kitchen"`
   - 解析目标区域并直接驱动底盘安全到达对应房间路点。
3. **场景巡检盘点（`INSPECT_SCENE`）**：如 `"盘点一下家里有什么东西"`、`"inspect kitchen"`
   - 巡检全屋或指定房间，识别所有已知物体、输出带 3D 坐标的物品清单，并自动写入空间记忆供后续任务复用。
4. **安全门控抓取（`PICK_OBJECT`）**：如 `"帮我拿红色杯子"`、`"pick up the green apple"`
   - 默认 `SafetyPolicy.allow_manipulation=False`，会确定性返回 `CAPABILITY_DISABLED` 拦截机械臂动作；显式开启 `--allow-manipulation` 后，先完成视觉定位与多帧验证，再执行预抓取对准与仿真抓取。
