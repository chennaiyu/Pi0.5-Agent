# 具身智能与 RUA 先验知识学习地图

本目录面向 `Pi0.5-Agent` 项目的研发与论文写作，用最精炼的篇幅补齐 **通用 AI Agent → RUA（Robot-Use Agent）→ VLA 双系统 → 通用任务泛化架构** 四块核心先验知识。

## 推荐阅读顺序

1. [01_ai_agent_foundations.md](./01_ai_agent_foundations.md)
   - **学什么**：Tool Calling（JSON Schema）、ReAct 循环、Plan-and-Execute、记忆系统（Memory）、护栏（Guardrails）与评测指标。
   - **为什么先看**：RUA 本质上是“AI Agent 范式在物理机器人上的延伸”，不懂通用 Agent 的上下文、工具协议与错误恢复机制，就写不出干净的 Robot Harness。
2. [02_rua_and_embodied_basics.md](./02_rua_and_embodied_basics.md)
   - **学什么**：RUA 与传统机器人栈/VLA 的区别、Robot Harness 设计、3D 坐标系（TF）与 RGB-D 针孔反投影、多帧时空一致性验证、公开 Benchmark（LIBERO / RoboCasa / ManiSkill）。
   - **为什么看**：物理世界比软件世界多出 3D 几何、噪声、遮挡与不可逆动作，这是 RUA 论文真正出创新点的地方。
3. [03_vla_and_dual_system.md](./03_vla_and_dual_system.md)
   - **学什么**：ACT / Diffusion Policy / OpenVLA / SmolVLA / $\pi_0$ 与 $\pi_{0.5}$ 的原理、Action Chunking、System 1 + System 2 双系统协同与失败监控恢复。
   - **为什么看**：理解底层轻量 VLA 擅长什么、短板在哪，才知道怎么设计 RUA ↔ VLA 的切换协议。
4. [04_generalization_architecture.md](./04_generalization_architecture.md)
   - **学什么**：如何把当前偏重“找东西 + 拿起来”的架构，升级为支持放置、开关抽屉、整理、递送等开放多任务的**通用可泛化 RUA 架构**（3D Scene Graph + 通用 Skill Registry + Verify-After-Act）。

## 与仓库代码的对照关系

- 领域契约与工具协议：`src/pi05_agent_core/pi05_agent_core/`
- ReAct Harness、编排器与动态记忆：`src/pi05_agent_application/pi05_agent_application/`
- 3D 感知、多帧校验与 VLM/YOLO 适配器：`src/pi05_agent_perception/pi05_agent_perception/`
- MuJoCo 仿真物理与适配器：`src/pi05_agent_sim/pi05_agent_sim/`
- 论文路线图与文献精读：[02_rua_vla_roadmap.md](../research/02_rua_vla_roadmap.md)、[03_rua_literature_review.md](../research/03_rua_literature_review.md)
- 文档总索引：[docs/README.md](../README.md)
