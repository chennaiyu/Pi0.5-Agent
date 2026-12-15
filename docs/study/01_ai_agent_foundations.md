# 01. 通用 AI Agent 核心先验知识（面向 RUA 研发）

> **核心结论**：做 RUA **必须懂** AI Agent 的核心原理，但不需要啃完所有企业级 RAG/客服 Agent 工程细节，只需吃透下面 **6 个直接决定机器人 Agent 架构成败的模块**。

---

## 1. 什么是 AI Agent？（与普通聊天大模型的区别）

普通 LLM 是 **单轮输入 → 输出文本**；AI Agent 是 **把 LLM 当作决策大脑，放进一个与外部环境持续交互的闭环中**：

```text
环境观测 (Observation) ──▶ 大模型推理 (Thought) ──▶ 调用工具/动作 (Action)
        ▲                                                   │
        └───────────── 工具执行并返回结果 (Result) ───────────┘
```

核心公式：**`Agent = LLM(大脑) + Planning(规划) + Memory(记忆) + Tools(工具) + Guardrails(护栏)`**。

---

## 2. Tool Calling / Function Calling（工具调用协议）

大模型本身不能直接移动机器人或查数据库，它通过**结构化 JSON**请求宿主机执行预定义工具：

1. **Tool Schema（工具说明书）**：用 JSON Schema 告诉模型每个工具的名字、作用、参数名与类型（例如本项目的 `ToolSpec.to_openai_tool()`）。
2. **Tool Call（模型发出调用请求）**：模型不直接回复自然语言，而是输出 `{"name": "nav_goto", "arguments": {"zone": "kitchen_table"}}`。
3. **Tool Execution & Observation（宿主机执行并回传）**：你的 Python 代码校验权限、真正执行动作，并把结果（成功/失败/3D 坐标/错误码）以 `role="tool"` 塞回对话历史，供模型决定下一步。

> **关键设计原则**：工具的粒度要“语义清晰、参数强类型、错误码明确”。粒度太细（如每次输出 1 毫秒关节力矩）大模型反应不过来；粒度太粗（如一个 `do_everything()`）就失去了跨任务泛化能力。

---

## 3. 主流 Agent 控制范式

| 范式 | 工作方式 | 优点 | 缺点 | 在 RUA 中的用法 |
| --- | --- | --- | --- | --- |
| **ReAct**（Reason + Act） | 每一步先写 Thought 推理，再调 1 个工具，看结果再想下一步 | 灵活、能根据实时反馈动态纠错 | 步数多时延迟高、上下文越积越长 | **本项目 `RUAAgentRunner` 的核心循环** |
| **Plan-and-Execute** | 先一次性生成完整多步计划，再按步骤执行，失败时触发 Replan | 减少大模型调用次数、延迟低 | 环境变化快时旧计划容易失效 | 适合长程任务做高层子目标拆解 |
| **Reflection / Verification** | 执行后用独立校验器检查结果是否达标，不达标则分析原因重试 | 显著降低幻觉与误执行 | 需要可靠的校验信号 | **本项目 3D 几何自检 + 多帧验证 + 失败恢复的核心思想** |

---

## 4. Agent 记忆系统（Memory）

Agent 的记忆分三层，对机器人尤其关键：

1. **工作记忆（Working Memory / Context Window）**：当前任务对话历史与工具调用轨迹（本项目 `trace: Sequence[AgentStep]`）。上下文太长会变慢、变贵、注意力分散，必须定期压缩或只保留关键摘要。
2. **情景/空间记忆（Episodic / Spatial Memory）**：跨任务记住“过去在什么时间、哪个地点看到过什么物体及其状态”（本项目 `InMemoryWorldModel`）。在物理世界里，**记忆一定会过期（物体会被人移动）**，因此必须引入**置信度衰减**与**冲突失效（Invalidation）**。
3. **语义/程序记忆（Semantic / Procedural Memory）**：固定常识与技能库（如“杯子通常在厨房或餐桌”、“打开抽屉需要先拉把手”）。

---

## 5. Guardrails（安全护栏与可控性）

在纯软件里调错工具最多报错；在物理机器人上调错工具可能撞坏设备或伤人。工业与科研级 Agent 必须有硬护栏（代码层强制执行，绝不只靠 Prompt 祈祷模型听话）：

* **工具白名单**：拒绝执行任何未注册工具名（本项目 `RobotToolRegistry`）。
* **显式安全策略门控**：敏感执行器动作必须通过策略开关（如 `SafetyPolicy.allow_manipulation`）。
* **预算硬上限**：最大步数 `max_steps`、单步超时、总任务截止时间 `deadline`、外部随时可触发的取消令牌 `is_cancelled`。
* **确定性降级（Graceful Degradation）**：大模型 API 断网、超时或输出非法 JSON 时，系统不能崩溃，必须有确定性兜底行为。

---

## 6. Agent 核心评测维度（写论文必看）

评价一个 Agent 好不好，不能只看“能不能跑通一次”，学术界通常看 4 组量化指标：
1. **有效性**：任务成功率（Success Rate, SR）、长程子目标完成率（Subgoal Progress）。
2. **效率与成本**：平均推理步数（Steps）、LLM/VLM 调用次数、端到端墙钟延迟（Wall-clock Latency）、Token 消耗。
3. **可靠性与安全性**：幻觉/干扰物误报率（FPR）、违规调用拦截率、失败后恢复成功率（Recovery Rate）。
4. **泛化性**：未见物体（Unseen Objects）、未见场景布局（Unseen Layouts）、动态扰动（Dynamic Perturbations）下的成功率保持度。
