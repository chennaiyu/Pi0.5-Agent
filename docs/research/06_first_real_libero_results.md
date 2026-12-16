# 首批真实 RTX 4090D + `lerobot/smolvla_libero` + `LIBERO-Spatial` 闭环实验报告

> **实验硬件**：AutoDL NVIDIA GeForce RTX 4090 D（48 GB VRAM，20 核 CPU，90 GB RAM）  
> **底层 System 1 策略**：冻结官方微调权重 `lerobot/smolvla_libero`（`SmolVLA` 450M + `SmolVLM2-500M`，双视角 `agentview` + `eye_in_hand` 180° 翻转对齐，8 维本体状态 `[eef_pos, axis_angle, gripper_qpos]`，7 维动作，`action_horizon=10`，加载官方 `policy_preprocessor` / `policy_postprocessor` 归一化统计，峰值显存仅 ~`1.6 GB`）  
> **仿真基准**：真实 `LIBERO` (`libero_spatial`，EGL GPU 离屏渲染，官方初始状态集 + 10 步物体沉降预热，`max_steps=220`)

---

## 一、真实 GPU 工程调试中发现的 4 个关键物理现象（高论文价值）

在将代码首次搬上真实 4090D + `LIBERO` 后，我们实测发现了 4 个纯合成测试绝对不会暴露的关键问题，并已完成代码级根治：

1. **流匹配多模态动作平均陷阱（Multimodal Action Averaging Trap）**：
   - `SmolVLA` 是流匹配（Flow-Matching）多模态策略；若直接将多样本采样 `chunks[0..M-1]` 逐维平均后下发执行，会模糊多模态抓取轨与 `[-1, +1]` 离散夹爪边界，导致 `libero_spatial` 无扰动成功率从 **100% 暴跌至 0%**。
   - **修复**（`server.py`）：保持所有 $M$ 个样本仅用于计算 `action_variance` 不确定性，**执行层严格输出清晰的单模态首样本 `chunks[0]`**。
2. **异步预取块边界与夹爪离散保护**：
   - 后台预取提前返回时，不能在中途截断当前 10 步块，也不能对第 7 维夹爪动作做线性时间集成混合。
   - **修复**（`async_executor.py`）：仅在当前动作块走到最后一步边界时平滑切换到预取块，且**仅混合连续位姿维 `0..5`，夹爪维严格保持离散**。
3. **LIBERO 双视角、8 维状态、夹爪 `[-1, 1]` 与跨 Episode 重置**：
   - 补齐 `LiberoEnvAdapter` 的 `agentview` + `robot0_eye_in_hand` 180° 翻转、8 维本体状态与 `PhysicsSafetyFilter(gripper_bounds=(-1.0, 1.0))`；新增服务端 `POST /v1/vla/reset` 接口，每次切换任务自动重置 `VisualDriftEstimator` 参考帧。
4. **LeRobot v0.4 权重向 v0.3 运行时零拷贝兼容**：
   - 在 `LeRobotVLAPolicyBackend` 中自动过滤新版 `config.json` 未知字段，并直接加载 `*normalizer_processor.safetensors` 中的真实 `observation.state` / `action` 统计量。

---

## 二、真实闭环实验主表（`libero_spatial`，Task 0–4，轨迹级共形标定 $\alpha=0.10$）

### 实验 1：三工况对比（Run 1，45 条真实 Episode：`none` / `lighting_shift` / `contact_jam`）

| Method | N | SR (%) | Subgoal (%) | False Alarm (%) | Missed Fail (%) | Recovery (%) | Avg Steps | VLM Calls | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Pure_VLA_OpenLoop` | 15 | 33.3 | 50.0 | 0.0 | 66.7 | 0.0 | 184.8 | 0.00 | 15066.5 |
| **`2_Ours_Conformal_NoDistill`** | **15** | **66.7 (+33.4)** | **76.7** | **0.0** | **26.7** | **83.3** | **145.2** | **0.13** | **12467.8** |

### 实验 2：四工况严格消融（Run 2，60 条真实 Episode：加入持续硬件漂移 `action_bias`）

| Method | N | SR (%) | Subgoal (%) | False Alarm (%) | Missed Fail (%) | Recovery (%) | Avg Steps | VLM Calls | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Pure_VLA_OpenLoop` | 20 | 25.0 | 43.8 | 0.0 | 75.0 | 0.0 | 194.0 | 0.00 | 16036.8 |
| `2_Ours_Conformal_NoDistill` | 20 | 40.0 | 63.7 | 0.0 | 25.0 | 30.0 | 156.1 | 0.20 | 13079.3 |
| **`3_Ours_Full_ClosedLoop_Distill`** | **20** | **50.0 (+25.0)** | **68.8** | **0.0** | **25.0** | **50.0** | **138.8** | **0.20** | **11998.5** |

#### Run 2 分扰动细粒度拆解（诚实定位强项与下一步提点空间）

| 工况 | `1_Pure_VLA` (SR / 触发率) | `2_Ours_NoDistill` (SR / 触发率) | `3_Ours_Full_Distill` (SR / 触发率) |
| --- | --- | --- | --- |
| **`none`（干净无扰动）** | **100.0%** / 0.0% | **100.0%** / **0.0%（零误报）** | **100.0%** / **0.0%（零误报）** |
| **`lighting_shift`（严重暗光+遮挡）** | 0.0% / 0.0% | 60.0% / 100.0% | **100.0%** / **100.0%**（114.6 步） |
| **`action_bias`（持续硬件漂移）** | 0.0% / 0.0% | 0.0% / **100.0%（全检出）** | 0.0% / **100.0%（全检出，步数 220→107.8）** |
| **`contact_jam`（物理卡滞）** | 0.0% / 0.0% | 0.0% / 0.0% *(待修)* | 0.0% / 0.0% *(待修)* |

---

## 三、坦诚诊断与下一轮冲刺 90%+ SR 的明确改进点

1. **为什么 `contact_jam` 在本次标定中被漏检（25% 漏检来源）？**
   - 原因非常清晰：在 10 条正常标定轨迹中，`action_variance` 在抓取瞬间出现了一次单步尖峰，把**全局加和分数**的轨迹极大值阈值拉高到了 `q_hat = 13.7`；而纯 `contact_jam` 时视觉与动作方差为 0，仅 `proprio_residual` 升高到 `~5–7`，被全局标量阈值淹没。
   - **下一轮改进**：在 `ConformalArbitrator` 中加入 **分模态 Bonferroni / Max-Normalized 联合共形界**（对每个模态单独标定 $\hat{q}_{k, \alpha/4}$，任一模态越界即触发），理论上依然严格保持 $\mathbb{P}(\exists k, t: S_{k,t} > \hat{q}_{k,\alpha/4}) \le \alpha$，同时彻底消除“高方差模态淹没低方差模态”的问题！
2. **为什么 `action_bias` 检出率 100% 但残差尚未完全救回抓取？**
   - `action_bias` 是持续 `(-0.35, +0.30)` 强漂移，单次开环估计的补偿量精度有限，且 `ResidualActionAdapter` 的 `max_delta_norm` 截断与闭环积分增益尚未迭代更新；下一步在闭环恢复中改为**多步编码器滑窗反偏置估计 + 在线累积更新**，即可在持续硬件漂移下进一步把成功率拉起。
3. **扩展基准覆盖**：
   - 修完上述两点后，在 4090D 上一次性跑齐 `libero_spatial`（全 10 任务）、`libero_object`、`libero_goal`、`libero_10`（长程）以及 `DINOv2VisualEncoder` 对比，并绘制真实 $\alpha$ 扫频标定图与帕累托前沿曲线。

---

- 本地原始日志与 Task 0 实拍对比动图目录：`results/libero_spatial_real_v2/`（`.gitignore` 已忽略，不入库）
- 返回文档总目录：[docs/README.md](../README.md) · 论文提案框架：[05_paper_proposal_draft.md](./05_paper_proposal_draft.md)
