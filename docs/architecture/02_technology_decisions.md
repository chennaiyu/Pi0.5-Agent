# 技术选型与说明

## ROS 2 发行版

推荐 **ROS 2 Jazzy + Ubuntu 24.04** 作为新项目基线，生命周期更长，适合新部署；若现有驱动只支持 Ubuntu 22.04，则选 **ROS 2 Humble**，不要为了升级重写驱动。验收时将发行版写入容器和 lockfile，避免混装。

## Agent 编排

推荐 Phase 1 使用 **确定性状态机/任务图 + 工具调用协议**，而不是直接依赖 LangChain/CrewAI 等大框架。原因是机器人任务需要可取消、可恢复、可审计、强类型和安全门控。后续如需复杂多轮规划，可把 LangGraph 放在 planner adapter 内，但不能替代 ROS 2 Action 和安全边界。

核心状态：RECEIVED -> PARSED -> SEARCH_PLANNED -> NAVIGATING -> OBSERVING -> VERIFIED -> COMPLETE；失败进入 RECOVERING，再转候选点或 FAILED/CANCELLED。

## pi0.5 边界

pi0.5 先作为本地 inference adapter，负责从结构化观测生成候选高层意图或动作建议；它不能直接拥有任意 ROS 2 权限。所有输出经过 schema 校验、工具白名单、置信度门控和安全策略。若模型资源不足，退化为规则 planner + 独立视觉 provider。

## 视觉

当前没有视觉模型。推荐先定义 `VisionProvider`，先用可替换的检测/分割实现验证数据流，再根据目标类别、延迟和 GPU 预算选择 GroundingDINO/YOLO-Seg、OWL-ViT 等方案。模型选择必须由真实场景评测决定，不在架构中硬编码。

## 导航与控制

推荐对接 Nav2 的 NavigateToPose/FollowWaypoints Action。底盘厂商接口封装为 ROS 2 adapter。机械臂电机接口属于独立硬件层；Phase 1 禁止 Agent 直接调用电机接口，Phase 2 使用 MoveIt 2/ros2_control 兼容的安全控制链。

## 仿真与实机

同一任务节点、消息和测试用例；通过 `config/sim.yaml`、`config/real.yaml` 选择传感器、TF、导航和 provider。仿真应提供确定性世界、传感器噪声开关和可注入故障。
