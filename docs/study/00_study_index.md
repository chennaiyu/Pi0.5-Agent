# 具身智能、RUA 与顶会论文先验知识学习地图

本目录面向 `Pi0.5-Agent` 项目的系统研发与顶会/顶刊论文写作，按 **“通用 AI Agent → 具身物理与 ROS 2/URDF → VLA 与双系统 → 泛化场景图 → 共形风险控制与论文实验”** 五步构建完整知识体系。

---

## 推荐学习顺序与通关自测题

### 1. [01_ai_agent_foundations.md](./01_ai_agent_foundations.md) — 通用 AI Agent 核心原理
- **核心内容**：Tool Calling 真实报文交互、ReAct / Plan-and-Execute / Reflexion 范式对比、上下文退化与三层记忆系统、硬护栏（Guardrails）与确定性降级、Agent 评测指标。
- **自测过关标准**：能画出一次完整 `tool_calls` ↔ `role="tool"` 的多轮报文流；能解释为什么机器人 Agent 不能只靠 System Prompt 做安全限制。

### 2. [02_rua_and_embodied_basics.md](./02_rua_and_embodied_basics.md) — RUA、3D 几何、URDF 与 ROS 2 基础
- **核心内容**：RUA vs 传统栈 vs VLA、$SE(3)$ 坐标变换（`map` / `base_link` / `ee_link` / OpenGL vs OpenCV 相机系）、RGB-D 针孔反投影公式推导、深度噪声处理、URDF vs MJCF 差异、ROS 2 核心通信原语（Topic/Service/Action/TF2）。
- **自测过关标准**：能手推像素 $(u, v, d)$ 到世界坐标 $(X, Y, Z)$ 的反投影公式；能说出把 ROS URDF 导入 MuJoCo 最容易踩的 3 个坑。

### 3. [03_vla_and_dual_system.md](./03_vla_and_dual_system.md) — 模仿学习、VLA 与双系统协同
- **核心内容**：为什么模仿学习会有 Covariate Shift、ACT（CVAE + Action Chunking）、Diffusion Policy 与 Flow Matching（$\pi_0/\pi_{0.5}$/SmolVLA 核心）、$\pi_{0.5}$ 三层结构解析、为什么不能“四层套娃”以及正确的双系统 + 数学仲裁拓扑。
- **自测过关标准**：能讲清为什么现代策略都预测 Action Chunk；能清楚反驳审稿人关于“RUA + $\pi_{0.5}$ 是不是冗余四层”的质疑。

### 4. [04_generalization_architecture.md](./04_generalization_architecture.md) — 3D 场景图与通用任务泛化架构
- **核心内容**：3D Scene Graph 学术脉络（ConceptGraphs / SayPlan）、`SkillPort` + PDDL 前置/后置条件、Predictive-Coding 3D 预期-观测残差（免手写规则校验）、如何从“找并抓”无缝泛化到 `LIBERO-Pro 2.0` 与 `RoboCasa`。
- **自测过关标准**：能用 3D 场景图与 `SkillRegistry` 推演“手占着杯子时如何去开抽屉拿苹果”。

### 5. [05_conformal_uncertainty_and_paper_craft.md](./05_conformal_uncertainty_and_paper_craft.md) — 共形风险控制、不确定性与顶会实验方法论
- **核心内容**：偶然/认知不确定性、VLA 低成本不确定性提取、Split Conformal Prediction 与在线 E-Value 鞅检验零基础推导（带数值算例）、双系统分层归因恢复、顶会实验设计与审稿人常见攻击点防线。
- **自测过关标准**：能口头解释为什么共形预测能在不假设高斯分布的前提下给出 $\mathbb{P}(\text{漏检}) \le \alpha$ 的统计保证；能画出 Risk-Latency Pareto 前沿图。

---

## 与仓库核心文档/代码的联动

- 文档总索引：[docs/README.md](../README.md)
- 论文初期框架与创新点：[05_paper_proposal_draft.md](../research/05_paper_proposal_draft.md)
- RUA 文献精读对比：[03_rua_literature_review.md](../research/03_rua_literature_review.md)
- Benchmark 选型指南：[04_benchmarks_guide.md](../research/04_benchmarks_guide.md)
