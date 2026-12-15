# RUA（Robot-Use Agent）核心文献精读与对比（2026.10–2026.12）

本文梳理 2026 年秋季以来最具代表性的 5 篇 RUA 核心工作，并提炼与 `Pi0.5-Agent` 论文定位的差异化切入点。

---

## 一、核心论文横向对比表

| 论文 / 框架 | 发布时间 & 机构 | 核心方法 | 评测基准 | 主要短板 / 槽点 |
| --- | --- | --- | --- | --- |
| **[OpenRUA](https://arxiv.org/abs/2610.02459)** (`arXiv:2610.02459`) | 2026.10.01 · UCL & CMU | 零抽象 Harness：Coding Agent 直连 ROS 2 终端与文档，“写代码做控制 + 文件 I/O 读感知” | CaP-Bench、[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | ① 强依赖闭源顶级模型；② 遇异常反复 debug 烧光轮数预算；③ 难以高频实时闭环；④ 实机直接执行生成代码风险高 |
| **[uni-robot-agent](https://arxiv.org/abs/2611.01560)** (`arXiv:2611.01560`) | 2026.11.02 · 清华 & UC Berkeley (BAIR) | 5 层模块化统一 Harness（Motion/Perception/Skills/Episode Control + Adapters），赋能开源模型（如 Qwen） | [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[RoboCasa](https://github.com/robocasa/robocasa)、[ManiSkill](https://github.com/haosulab/ManiSkill) | ① 强依赖预定义技能库，毫米级精细/强接触操作弱；② 长程任务易误差累积；③ 缺少动态空间记忆与 3D 抗干扰自检 |
| **Fast-RUA** | 2026.12.03 | 专用 **3D 感知工具**卸载几何计算 + 精简推理 SFT + 仿真 RL 后训练，决策延迟压至 **< 1s** | LIBERO（88.76% SR）、真机长程 | ① 需额外 SFT + RL 训练成本；② 偏单工作台操作，缺少跨房间动态记忆失效与 VLA 恢复闭环 |
| **SpecRUA / FlashRUA** | 2026.12.10 | `SpecRUA`：只读工具推测 + 阶段间动作推测（延迟 -19%，Token -20.3%）；`FlashRUA`：异步 1-token 视觉终止（3.15× 加速） | LIBERO-Pro、RoboTwin | 聚焦纯系统加速，未解决视觉干扰物误报、动态环境记忆过期、抓取失败诊断恢复问题 |
| **Unified-RUA** | 2026.12.11 · 华南理工 & 港中大 & 武大 | 4B 冻结头部 VLM 内通过专用子词表 + 互补 Logit Masking + 勒让德并行轨迹解码，一统推理与 $\ge 20\text{ Hz}$ 连续控制 | 多模态 VQA + 零样本桌面抓放 | ① 需改解码架构并重新联合训练 4B 模型；② 去掉显式 3D 几何/安全验证门控，对物理干扰和长程记忆缺少硬护栏 |

---

## 二、五大共识与技术趋势

1. **Harness 基础设施和模型权重同等重要**：`uni-robot-agent` 明确证明，同一模型放进更规范的工具 Harness 后得分可大幅跃升；把复杂 3D 几何计算封装成专用工具（`Fast-RUA`）比让 LLM 徒手算空间坐标更稳更快。
2. **纯 RUA 的三大天然瓶颈**：① 推理延迟高（催生了 `Fast-RUA` / `SpecRUA` / `FlashRUA`）；② 精细连续控制弱（催生了 `Unified-RUA` 和 RUA+VLA 双系统）；③ 长程误差累积与 2D 视觉幻觉（目前仍缺乏系统性解决）。
3. **LIBERO / LIBERO-PRO / RoboCasa / ManiSkill 已成 RUA 论文黄金标准榜单**：其中 **LIBERO** 与 **RoboCasa** 底层都是 MuJoCo，最容易与本项目现有 MuJoCo 栈对接并和开源 VLA/RUA 公平打榜。

---

## 三、我们项目的差异化论文切入点（避开已卷方向，直击空白区）

对比上述 5 篇论文，**加速（Fast/Spec/Flash-RUA）**和**单模型联合重训（Unified-RUA）**已经有人抢先占位；但下面 3 个真实部署刚需仍然非常空，且**无需重训大模型（Training-Free / Plug-and-Play）**：

1. **可验证的 3D 自检与干扰物拒识（Verification-in-the-Loop RUA）**
   - 把“RGB-D 3D 点云几何校验 + 多帧时空一致性”做成显式验证门控，专门测试并击败纯 2D RUA 在同色/同类干扰物和遮挡场景下的幻觉误报。
2. **动态空间记忆与主动失效纠错（Dynamic Memory + Invalidation）**
   - 针对长程跨房间/多轮任务，引入置信度时间衰减 + 实地复核冲突检测（`memory_invalidate`），解决“物体被移动后静态记忆反而误导机器人”的痛点，并配合 Fast-Slow 路由同步降低 VLM 调用延迟。
3. **免重训的 Failure-Aware RUA ↔ VLA 双系统恢复协议**
   - 相比 `Unified-RUA` 重训 4B 模型，我们保持 System 2（任意开源 LLM/VLM）和 System 1（任意开源轻量 VLA，如 `SmolVLA` / $\pi_{0.5}$）完全解耦，通过 `ExecutionMonitor` 检测 VLA 停滞/空抓/偏移并回传结构化诊断，由 RUA 触发视角重调或子目标恢复。
