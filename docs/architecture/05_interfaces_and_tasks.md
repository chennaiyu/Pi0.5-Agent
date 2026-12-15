# 当前接口、RUA 工具与可实现任务清单

## 一、核心端口接口（`pi05_agent_core.ports`）

所有核心端口保持纯 Python、与 ROS 2、仿真器和具体模型运行时完全解耦：

| 接口 | 职责 | 当前实现 |
| --- | --- | --- |
| `GoalParser` | 自然语言 → `TargetSpec`（标签、属性、位置提示） | `RuleBasedGoalParser`、`OpenAICompatibleGoalParser` |
| `IntentClassifier` | 自然语言 → `TaskType` 意图路由 | `RuleBasedIntentClassifier` |
| `SearchPlanner` | `TargetSpec` → 优先级排序并去重的候选路点 | `WaypointSearchPlanner` |
| `NavigationPort` | 驱动机器人底盘移动到指定路点 | `MuJoCoNavigationAdapter`、`Nav2NavigationAdapter`（ROS 2 占位） |
| `VisionPort` | 视觉扫描、3D 几何/语义检测与多帧验证 → `TargetObservation` | `MuJoCoVisionAdapter`（可插拔 `rgbd` / `vlm` / `yolo`） |
| `WorldMemoryPort` | 动态空间记忆与 3D 场景图（含衰减与 `invalidate`） | `InMemoryWorldModel`、`DynamicSceneGraph` |
| `SkillPort` | **通用可插拔技能接口**（替代单一 `pick`，支持拿放/铰接/VLA） | `MuJoCoPickSkill`、`MuJoCoPlaceSkill`、`RemoteVLASkillAdapter` |
| `ManipulationPort` | Phase 2 抓取接口（兼容旧用例，受 `SafetyPolicy` 门控） | `MuJoCoManipulationAdapter` |
| `RUAPolicyPort` | 高层 RUA ReAct 工具决策策略 | `DeterministicRUAPolicy`、`OpenAICompatibleRUAPolicy` |
| `EventSink` / `FeedbackSink` | 审计状态事件（`TaskEvent`）与实时进度（`TaskFeedback`） | `ConsoleAuditSink`、`ConsoleFeedbackSink`（经 `TaskTelemetryEmitter` 统一发射） |

## 二、RUA Robot Harness 暴露的标准工具（`RobotToolRegistry`）

全部支持导出 OpenAI / Qwen / DeepSeek 原生 Function Calling JSON Schema（`ToolSpec.to_openai_tool()`）：

1. `list_zones` — 列出可达区域路点（按 `location_hint` 优先排序）
2. `scene_summary` — 读取当前动态 3D 场景图摘要（位置、持握状态、物体与关系边）
3. `memory_query` — 查询空间记忆与衰减置信度
4. `memory_invalidate` — 现场复核发现物体不在原位时作废过期记忆
5. `nav_goto` — 受 `allow_navigation` 门控的底盘导航
6. `vision_scan` — 机载 RGB-D 3D 点云校验 + 2 帧时空一致性扫描
7. `execute_skill` — 受 `allow_manipulation` 与符号前置条件门控的通用技能调用（`pick`、`place` 及远端 VLA 技能）
8. `manip_pick` — 向后兼容的单目标抓取工具

## 三、Client-Server 推理协议与双系统桥接（`pi05_agent_runtime` & `conformal_arbitrator`）

- `GET /health`：返回模型元信息（`backend`、`model_name`、`device`、`action_horizon`）及当前已蒸馏残差样本数 `residual_demos`。
- `POST /v1/vla/act`：接收 `VLAActionRequest`（子指令 + Base64 图像 + 本体/目标位姿 + `num_samples` + 可选 `context_embedding`），服务端通过 `VisualDriftEstimator` 计算真实视觉特征余弦漂移并应用语义门控残差，返回 `VLAActionResponse`。
- `POST /v1/vla/distill`：接收 `RecoveryDistillRequest`（上下文键/嵌入 + 状态特征 + System 2 验证通过的恢复动作残差），毫秒级更新 `ResidualActionAdapter` 快权重与语义原型。
- `POST /v1/vla/feedback`：接收 `ResidualFeedbackRequest`（`improved: bool`），当激活残差未改善共形风险时自动触发安全回滚降权（Safe Conformal Rollback）。
- `ConformalArbitrator` + `DecisionCriticalScorer`（`pi05_agent_application/conformal_arbitrator.py`）：联合四模态（`visual_drift`、`action_variance`、`residual_3d`、`proprio_residual`），支持 `split`（含轨迹级 `calibrate_episodes()`）、`martingale` 与非平稳 `aci` 三种仲裁模式及四类故障归因。
- `DualSystemClosedLoopController` + `AsyncChunkExecutor` + `PhysicsSafetyFilter`（`pi05_agent_runtime/closed_loop.py`, `async_executor.py`）：端到端串联后台预取、块内实时共形中断、System 2 恢复、自动蒸馏与安全回滚。
- 客户端 `RemoteRuntimeClient` & `RemoteVLASkillAdapter` 内置超时与确定性降级。

## 四、当前可实现的 5 类核心任务

1. **视觉寻物（`FIND_OBJECT`）**：支持空间记忆引导、同色干扰物 3D 形状拒识、2 帧时空一致性确认与冲突记忆作废恢复。
2. **定点导航（`NAVIGATE_TO_ZONE`）**：自然语言指定目标房间并安全抵达。
3. **全屋 / 单间巡检盘点（`INSPECT_SCENE`）**：巡检房间并把所有验证物体写入动态 3D 场景图。
4. **安全门控抓取（`PICK_OBJECT`）**：默认 `allow_manipulation=False` 拦截返回 `CAPABILITY_DISABLED`；开启后定位并执行抓取。
5. **跨房间拿放与多步复合任务（RUA 模式）**：如 `"去厨房拿红杯子放到书房"`、`"去厨房找红杯子，然后去书房把绿苹果抓起来"`，通过 `DynamicSceneGraph` + `SkillRegistry` 端到端闭环执行。

---

- 返回总目录：[docs/README.md](../README.md) · 论文规划：[05_paper_proposal_draft.md](../research/05_paper_proposal_draft.md)
