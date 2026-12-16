# Pi0.5-Agent 文档总目录

本目录统一收纳项目的**系统架构、工程规范、科研路线与先验学习资料**。

---

## 1. 系统设计与接口架构（`architecture/`）

- [01_requirements.md](./architecture/01_requirements.md) — 需求基线与范围界定
- [02_technology_decisions.md](./architecture/02_technology_decisions.md) — 核心技术选型与取舍
- [03_architecture.md](./architecture/03_architecture.md) — 分层系统架构与 6 条可靠性铁律
- [04_ros_interfaces.md](./architecture/04_ros_interfaces.md) — ROS 2 Action / Topic / Service 契约草案
- [05_interfaces_and_tasks.md](./architecture/05_interfaces_and_tasks.md) — 当前核心端口、RUA 工具与 4 类可实现任务清单
- [06_launch_plan.md](./architecture/06_launch_plan.md) — ROS 2 启动入口规划（原 `launch/README.md`）

## 2. 工程规范与测试状态（`engineering/`）

- [01_development_standard.md](./engineering/01_development_standard.md) — 工业化开发规范与 CI 门槛
- [02_test_plan.md](./engineering/02_test_plan.md) — 单元、仿真与实机测试计划
- [03_initial_code_map.md](./engineering/03_initial_code_map.md) — 初始代码地图
- [04_refactor_status.md](./engineering/04_refactor_status.md) — ROS 2 多包拆分与重构状态
- [06_autodl_deployment_guide.md](./engineering/06_autodl_deployment_guide.md) — **AutoDL RTX 4090 一键配环境与 LIBERO 实测部署手册**

## 3. 科研路线与文献综述（`research/`）

- [01_roadmap_risks.md](./research/01_roadmap_risks.md) — 工程里程碑（M0–M5）与风险缓解策略
- [02_rua_vla_roadmap.md](./research/02_rua_vla_roadmap.md) — **RUA + 轻量 VLA 双系统升级与论文路线图**
- [03_rua_literature_review.md](./research/03_rua_literature_review.md) — **2026.10–12 核心 RUA 文献精读与对比**（OpenRUA / uni-robot-agent / Fast-RUA / SpecRUA / Unified-RUA）
- [04_benchmarks_guide.md](./research/04_benchmarks_guide.md) — **公开 Benchmark 选型与对接指南**（LIBERO / LIBERO-Pro 2.0 / RoboCasa / RoboDojo / RoboTwin / ManiSkill3）
- [05_paper_proposal_draft.md](./research/05_paper_proposal_draft.md) — **顶会/顶刊论文初期框架与高竞争力创新点提案**（Conformal 双系统仲裁 + 3D 残差 + 8 页结构提纲）
- [06_first_real_libero_results.md](./research/06_first_real_libero_results.md) — **首批真实 RTX 4090D + `SmolVLA` + `LIBERO-Spatial` 闭环实验报告与误差诊断**

## 4. 先验知识学习库（`study/`）

- [00_study_index.md](./study/00_study_index.md) — 学习地图与推荐阅读顺序
- [01_ai_agent_foundations.md](./study/01_ai_agent_foundations.md) — 通用 AI Agent 核心先验（Tool Calling / ReAct / Memory / Guardrails）
- [02_rua_and_embodied_basics.md](./study/02_rua_and_embodied_basics.md) — RUA 与具身机器人基础（TF / RGB-D 反投影 / 多帧验证 / Benchmark）
- [03_vla_and_dual_system.md](./study/03_vla_and_dual_system.md) — VLA 与 System 1 + System 2 双系统协同原理
- [04_generalization_architecture.md](./study/04_generalization_architecture.md) — 从单一寻物抓取到通用多任务的泛化架构设计
- [05_conformal_uncertainty_and_paper_craft.md](./study/05_conformal_uncertainty_and_paper_craft.md) — **不确定性量化、共形风险控制（含 E-Value 鞅检验推导）与顶会实验方法论**
