# 公开 Benchmark 选型与对接指南（RUA + VLA 论文专用）

本文整理 2026 年学术界公认的 6 个 RUA / VLA 核心公开 Benchmark，按**与本项目（MuJoCo + 移动双臂 + RUA/VLA 双系统）的契合度与算力友好度**给出选型建议与对接方式。

---

## 一、主流公开 Benchmark 横向对比

| Benchmark | 官方入口 / 组织 | 物理引擎 | 核心任务与特色 | 算力门槛 | 与本项目的契合度 |
| --- | --- | --- | --- | --- | --- |
| **LIBERO & LIBERO-Pro 2.0** | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)、[LIBERO-X](https://arxiv.org/abs/2602.06556) | **MuJoCo** (robosuite) | 桌面多任务与长程操作（Spatial/Object/Goal/Long）；**LIBERO-Pro 2.0 新增 42 种静/动态扰动**（光照变化、相机掉帧、干扰物、运行时改指令） | **低**（单卡 T4/3060 可跑评估） | ★★★★★ **首选主榜**：开源 VLA（[SmolVLA](https://arxiv.org/abs/2506.01844)/[OpenVLA](https://arxiv.org/abs/2406.09246)/[$\pi_0$](https://arxiv.org/abs/2410.24164)）与 RUA（[OpenRUA](https://arxiv.org/abs/2610.02459)/Fast-RUA/SpecRUA）权重最全，扰动评测直击我们“共形自检+失败恢复”创新点 |
| **RoboCasa** (`RoboCasa365`) | [robocasa/robocasa](https://github.com/robocasa/robocasa) | **MuJoCo** (robosuite) | 大规模程序化生成家庭厨房环境，专注**移动操作与长程复合任务**（开柜/抽屉、拿放、多区域协作） | **中**（单卡 3060/4090） | ★★★★★ **移动操作扩展首选**：同为 MuJoCo 栈，天然验证动态 3D 场景图记忆与 `SkillRegistry` 泛化 |
| **RoboTwin 2.0** | [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) | SAPIEN | 专注**双臂协作操作（Bimanual Manipulation）**与强领域随机化 | 中（推荐 Linux + 独立 GPU） | ★★★★☆ 贴合本项目双臂定位，且 `SpecRUA` 在上面有现成对比数据 |
| **RoboDojo** | [RoboDojo-Benchmark/RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | Isaac Sim | 42 仿真 + 18 真机任务，显式划分 **Generalization / Memory / Precision / Long-Horizon / Open-Vocab** 五大维度 | **高**（需 Isaac Sim + 较高显存） | ★★★★☆ [uni-robot-agent](https://arxiv.org/abs/2611.01560) 主刷榜单，若后续有云端 4090/A100 强烈建议补充对比 |
| **ManiSkill3** | [haosulab/ManiSkill](https://github.com/haosulab/ManiSkill) | SAPIEN / PhysX | GPU 超大规模并行仿真（上万 FPS），支持精细铰接物体与强化学习 | 中（需 CUDA GPU） | ★★★☆☆ 适合后续做 RL 策略微调或快速大规模评测 |
| **SIMPLEREnv** | [simpler-env/SimplerEnv](https://github.com/simpler-env/SimplerEnv) | SAPIEN / ManiSkill3 | 专注 **Real-to-Sim 评估**（Google Robot / WidowX），验证仿真分数与真机相关性 | 中（单卡可跑） | ★★★☆☆ 适合作为纯 VLA Baseline 的跨环境一致性对照 |

---

## 二、推荐的论文实验组合（性价比最高）

针对**单卡 3060 / Google Colab / 少量云端 4090** 的算力预算，最稳妥的“双基准”组合是：

1. **主基准：`LIBERO-Long` + `LIBERO-Pro 2.0`（静态干扰物 + 动态运行扰动子集）**
   * **用来证明什么**：在公开标准榜单上，**“RUA（3D 自检 + Fast-Slow 路由 + 失败恢复）+ 开源轻量 VLA（如 `SmolVLA` / `OpenVLA`）”** 相比纯 VLA 和纯 2D RUA，在长程和扰动场景下成功率更高、误报更低、延迟更优。
2. **扩展基准：`RoboCasa`（或本项目自建动态扰动 MuJoCo 4 房间公寓）**
   * **用来证明什么**：验证**动态 3D 场景图记忆（`DynamicSceneGraph` + `memory_invalidate`）**在跨区域、物体被移动时的长程搜索效率与泛化能力（支持 `pick`、`place`、`open` 等多技能组合）。

---

## 三、如何把公开 Benchmark 接到 `Pi0.5-Agent`？（零核心代码改动）

因为本项目的 `pi05_agent_core` 和 `pi05_agent_application` 完全解耦，接入 `LIBERO` 或 `RoboCasa` 时只需新增 1 个环境适配器包（无需动核心大脑）：

```text
LIBERO / RoboCasa Env (MuJoCo)
        │
        ├─▶ BenchmarkVisionAdapter (实现 VisionPort)
        │     • 读取 env 返回的 agentview_image + depth + 相机内外参
        │     • 接入现有 ColorBlob / VLM / YOLO-World + TemporalConsistencyVerifier
        │
        ├─▶ BenchmarkSkillAdapter (实现 SkillPort / SkillRegistry)
        │     • 注册 pick / place / open / close 技能
        │     • 底层通过 pi05_agent_runtime.RemoteRuntimeClient 调用云端/3060 上的 SmolVLA / π0.5
        │
        └─▶ 复用现有 RUAAgentRunner + DynamicSceneGraph + SafetyPolicy + RUARunMetrics
```

### 快速搭建参考（建议在 Ubuntu / WSL2 或云端 Linux GPU 上执行）
* **LIBERO**：`git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git`（搭配 Hugging Face `lerobot` 里的 `SmolVLA` / `OpenVLA` 开源权重，通过 `scripts/run_runtime_server.py` 启动远端推理服务，本地直接通过 `RemoteRuntimeClient` 调用）。
* **LIBERO-PRO**：`git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git`（即插即用替换 LIBERO 评测脚本，专门压测扰动鲁棒性）。
* **RoboCasa**：`git clone https://github.com/robocasa/robocasa.git`（基于 `robosuite` + `mujoco`，开箱即用家庭厨房长程任务）。
