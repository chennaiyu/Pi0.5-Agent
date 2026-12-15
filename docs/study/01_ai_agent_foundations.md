# 01. 通用 AI Agent 核心先验知识（深度版）

> **核心结论**：RUA 是通用 AI Agent 在物理世界中的延伸。你不需要钻研企业客服 RAG 或复杂多 Agent 聊天框架，但必须把 **Tool Calling 协议、控制循环范式、上下文与记忆管理、确定性护栏、系统评测** 这 5 块吃透——它们直接决定了你 Robot Harness 的代码质量和论文效率指标。

---

## 1. AI Agent 的形式化定义

把 AI Agent 放进控制论/决策论框架看，它是一个在离散决策步 $k = 1, 2, \dots, K$ 上运行的闭环策略：

$$a_k = \pi_{\text{LLM}}(g, \mathcal{T}, h_{1:k-1}, o_k)$$

- $g$：用户自然语言目标（Goal）；
- $\mathcal{T}$：宿主机暴露给模型的工具集合及其 JSON Schema（Tools）；
- $h_{1:k-1} = \{(o_1, \tau_1, a_1, r_1), \dots\}$：历史交互轨迹（含思考 $\tau$、工具调用 $a$、工具返回 $r$）；
- $o_k$：当前环境观测（场景图摘要、视觉验证结果、错误码等）。

**一句话区分“普通大模型”与“Agent”**：普通 LLM 是开环文本映射；Agent 是**带有外部状态读写、工具执行反馈和终止判断的闭环决策系统**。

---

## 2. Tool Calling / Function Calling 底层交互全过程

很多新手以为大模型“自己运行了代码”，其实完全不是。以 OpenAI / Qwen / DeepSeek 通用的 Chat Completions 协议为例，一次工具调用的真实往返是这样的（本项目实现见 `src/pi05_agent_application/pi05_agent_application/rua_policies.py`）：

### 第 1 步：宿主机把工具说明书（JSON Schema）和问题发给 LLM
```json
{
  "model": "qwen-plus",
  "messages": [
    {"role": "system", "content": "你是机器人智能体，必须先查空间记忆再探索。"},
    {"role": "user", "content": "去厨房找红杯子"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "memory_query",
        "description": "查询3D空间记忆中之前见过的物体",
        "parameters": {
          "type": "object",
          "properties": {
            "label": {"type": "string"},
            "color": {"type": "string"}
          },
          "required": ["label"]
        }
      }
    }
  ]
}
```

### 第 2 步：LLM 不直接回答，而是返回结构化 `tool_calls`
```json
{
  "role": "assistant",
  "content": "我先查一下空间记忆里有没有红杯子的记录。",
  "tool_calls": [
    {
      "id": "call_01",
      "type": "function",
      "function": {
        "name": "memory_query",
        "arguments": "{\"label\": \"cup\", \"color\": \"red\"}"
      }
    }
  ]
}
```

### 第 3 步：宿主机（你的 Python 代码）校验权限并真正执行，再把结果塞回对话
```json
{
  "role": "tool",
  "tool_call_id": "call_01",
  "content": "{\"ok\": true, \"found\": false}"
}
```
随后宿主机把更新后的 `messages` 再发给 LLM，进入下一轮推理，直到模型不再返回 `tool_calls`、输出最终结论（或触发步数/超时上限）。

### 工具设计（Tool Engineering）的 4 条黄金法则
1. **原子且正交**：`nav_goto` 只管移动，`vision_scan` 只管感知，`execute_skill` 只管操作，不要把三个动作硬塞进一个黑盒工具里。
2. **返回结构化错误码，而不是抛堆栈**：告诉模型 `{"ok": false, "reason_code": "CAPABILITY_DISABLED", "error": "manipulation disabled"}` 比返回 50 行 Python Traceback 有效十倍。
3. **参数尽量用枚举/规范名**：在 Schema 的 `description` 里明示合法值范围（如房间名、颜色名），能把模型胡编参数的概率压低一个数量级。
4. **读写分离**：把“只读感知工具”（`memory_query`、`scene_summary`、`vision_scan`）和“物理状态改变工具”（`nav_goto`、`execute_skill`）明确区分——这也是 `SpecRUA` 做安全推测执行的前提。

---

## 3. 四大经典 Agent 推理与控制范式对比

| 范式 | 核心机制 | 优势 | 劣势 | 具身 RUA 中的角色 |
| --- | --- | --- | --- | --- |
| **ReAct** (Yao et al., ICLR 2023) | 交替生成 `Thought → Action → Observation` | 强闭环，随时根据视觉/物理反馈改道 | 每步都调一次 LLM，长程任务延迟和 Token 线性暴涨 | **底层通用循环框架**（本项目 `RUAAgentRunner`） |
| **Plan-and-Execute** | 顶层 Planner 一次生成步骤列表，Executor 逐步跑，异常时 Replan | 正常情况下 LLM 调用次数极少、延迟低 | 遇到动态扰动时原计划易大面积作废 | 适合长程多房间任务的宏观规划 |
| **Reflexion / Self-Refine** | 失败后显式生成自然语言反思（Reflection），存入情景记忆指导重试 | 能从错误中总结教训，提升二次尝试成功率 | 纯文本反思缺乏物理几何精度，容易“嘴上反思对了、手上还是抓偏” | 结合 **3D 残差归因** 升级为物理可验证的失败恢复 |
| **Code-as-Policies / Coding Agent** (`OpenRUA`) | LLM 直接写 Python/ROS 脚本控制机器人 | 表达力极强，可动态写循环与条件判断 | 实机安全风险大、异常 debug 极易烧光 Token 预算 | 适合仿真探索，实机必须严格沙盒与能力门控 |

---

## 4. 上下文管理（Context Engineering）与三层记忆

### 为什么上下文越长 Agent 越傻？
1. **Lost-in-the-Middle（中间信息遗忘）**：当 `trace` 累积到 20 轮以上，塞满历史图像与大段 JSON，大模型对中间步骤的注意力显著下降；
2. **延迟与显存二次增长**：KV Cache 与多模态视觉 Token（一张图常占 256~1024 Tokens）会让后续每轮推理越来越慢。

### 解决思路：三层记忆分离
1. **工作记忆（Working Memory）**：只保留最近几步的原始观测 + 紧凑的 **3D 场景图摘要（`scene_summary`）**，而不是把历史 20 张原始高清图全塞在上下文里。
2. **动态情景/空间记忆（Dynamic Spatial Memory）**：跨任务持久化物体位置与拓扑边（本项目 `DynamicSceneGraph`），**必须带时间衰减与冲突失效机制**——软件数据库里的数据不会自己跑掉，但物理世界里的杯子会被人端走！
3. **程序性记忆（Procedural Memory）**：把可复用的原子技能（`SkillRegistry`）和历史失败经验（如某类物体的抓取偏置/避障约束）沉淀下来，减少大模型每次重复试错。

---

## 5. 硬护栏（Guardrails）与确定性降级

**铁律：安全边界必须写在确定性宿主机代码里，绝不能只写在 System Prompt 里！**

本项目落地的 5 道工业级护栏：
1. **工具白名单（Allowlist）**：任何不在 `RobotToolRegistry` 注册表中的工具名直接拦截拒绝；
2. **能力与安全门控（`SafetyPolicy`）**：`allow_navigation` / `allow_manipulation` 在执行前强制检查；
3. **符号前置条件（Precondition Check）**：`pick` 前检查 `holding is None` 和 `observation_id` 已验证，`place` 前检查确实拿着物体；
4. **硬资源预算**：`max_steps`（防死循环）、`deadline`（防超时悬挂）、`is_cancelled`（支持外部急停/取消）；
5. **确定性降级（Fallback）**：API 断网、限流、返回非法 JSON 或远端 GPU 推理服务挂掉时，有确定性的本地回退或结构化失败码（`PROVIDER_UNAVAILABLE`），绝不抛未捕获异常让机器人失控。

---

## 6. Agent 论文必须报告的评测指标

不要只报一个笼统的“成功率”！审稿人通常看这 4 维：
1. **任务完成度**：Success Rate (SR)、长程子目标完成率（Subgoal Completion / Progress）、路径效率（SPL）。
2. **效率与算力开销**：Avg Steps / Episode、VLM/LLM Calls per Episode、Wall-Clock Latency (s)、Total Tokens。
3. **安全性与可信度**：False Positive Rate (FPR，干扰物误报率)、Unsafe Action Intercept Rate、Missed Failure Rate（漏检率，对应共形风险界 $\alpha$）。
4. **恢复与泛化**：Recovery Success Rate（失败后拉回成功的比例）、OOD / 扰动掉点幅度（$\Delta\text{SR}$）。

---

## 延伸阅读与参考链接

- **ReAct 原论文**：[ReAct: Synergizing Reasoning and Acting in Language Models (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- **本仓库对应代码**：`src/pi05_agent_application/pi05_agent_application/rua_tools.py`、`rua_policies.py`、`rua_runner.py`
- **下一篇**：[02. RUA、3D 几何、URDF 与 ROS 2 核心先验](./02_rua_and_embodied_basics.md)
