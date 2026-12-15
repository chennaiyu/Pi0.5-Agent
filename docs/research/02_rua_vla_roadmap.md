# RUA + 轻量 VLA 双系统升级与论文研发路线图

## 1. 论文核心定位

**方向**：*Verifiable Fast-Slow RUA + Lightweight VLA*（可验证快慢双系统机器人使用智能体）

- **System 2（RUA 高层大脑，`pi05_agent_application`）**：通用 LLM/VLM 通过标准化的 JSON-Schema Robot Harness 进行多步 ReAct 推理，负责任务拆解、动态 3D 空间记忆查询与失效更新、Fast-Slow 感知路由与失败恢复。
- **System 1（轻量 VLA / 技能执行层，`pi05_agent_runtime`）**：挂接在 `ManipulationPort` 后的高频连续控制策略（如 `SmolVLA`、$\pi_{0.5}$ / `OpenVLA` 开源权重或 `ACT`），负责 10~50Hz 精细抓取与操作，由执行监控器实时反馈异常。

### 三个可做消融实验的核心创新点
1. **3D-Grounded Verification Gate**：RGB-D 点云 3D 几何校验 + 多帧时空一致性门控，降低 2D VLM 面对同色/同类干扰物的误报与幻觉。
2. **Dynamic Confidence-Decaying Spatial Memory + Fast-Slow Routing**：引入时间衰减置信度与现场冲突失效机制（`memory_invalidate`），结合不确定性触发的按需 VLM 调用，降低长程探索路径长度与推理延迟。
3. **Failure-Aware RUA ↔ VLA Recovery Protocol**：在底层 VLA 执行过程中监测停滞（Stuck）、空抓（Empty Grasp）或偏移，中止失败轨迹并交回 RUA 重规划视角/子目标。

---

## 2. 四阶段改造计划

### 阶段 1：标准 RUA Tool-Calling Harness（已完成基础落地）
- 在 `pi05_agent_core` 定义 `ToolSpec`、`ToolCall`、`ToolResult`、`AgentStep`、`PolicyDecision`、`RUARunMetrics`、`RUAPolicyPort`。
- 在 `pi05_agent_application/rua_harness.py` 实现 `RobotToolRegistry`（6 个带安全门控的标准 JSON-Schema 工具）、`OpenAICompatibleRUAPolicy`、`DeterministicRUAPolicy` 与有界 `RUAAgentRunner`。
- 升级 `InMemoryWorldModel` 支持指数时间衰减与 `invalidate()` 冲突失效。

### 阶段 2：Fast-Slow 感知路由器与动态扰动压测（下一步，本地无 GPU 可做）
- 在 `pi05_agent_perception` 实现 `FastSlowVisionRouter`：高置信度或明确空视野走本地毫秒级检测；边界置信度或记忆冲突时按需唤醒 VLM。
- 在 MuJoCo 公寓中增加动态物体重排测试集（Dynamic Perturbation Benchmark），量化对比：成功率、误报率、平均步数、VLM 调用次数与总延迟。

### 阶段 3：新增 `pi05_agent_runtime`，对接公开 Benchmark + 轻量 VLA（Colab / 3060）
- 接入 **LIBERO（重点 `LIBERO-Long` / `LIBERO-Object` / `LIBERO-Spatial`）** 或 **RoboCasa**（均为 MuJoCo 体系）。
- 实现 `VLAManipulationAdapter`（HTTP/本地推理客户端调用 `SmolVLA` / $\pi_{0.5}$ 权重）与 `ExecutionMonitor`（检测停滞/空抓并回传结构化失败原因给 RUA）。

### 阶段 4：论文对比与消融实验矩阵
- **Baselines**：(1) 纯 VLA；(2) 纯 2D RUA（无 3D 验证、无记忆）；(3) RUA + VLA（无失败恢复）；(4) 完整方法。
- **Ablations**：`w/o 3D Verification`、`w/o Dynamic Memory`、`w/o Fast-Slow Router`、`w/o Failure Recovery`。
- **Metrics**：Task Success Rate (SR)、Long-Horizon Subgoal Completion、Distractor FPR、Avg Decision Latency (ms)、VLM Calls/Episode、Recovery Rate。
