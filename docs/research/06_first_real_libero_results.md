# 真实 RTX 4090D + `lerobot/smolvla_libero` + `LIBERO-Spatial` 闭环实验报告

> **实验硬件**：AutoDL NVIDIA GeForce RTX 4090 D（48 GB VRAM，20 核 CPU，90 GB RAM）  
> **底层 System 1 策略**：冻结官方微调权重 `lerobot/smolvla_libero`（`SmolVLA` 450M + `SmolVLM2-500M`，双视角 `agentview` + `eye_in_hand` 180° 翻转对齐，8 维本体状态 `[eef_pos, axis_angle, gripper_qpos]`，7 维动作，`action_horizon=10`，加载官方 `policy_preprocessor` / `policy_postprocessor` 归一化统计，峰值显存仅 ~`1.6 GB`）  
> **仿真基准**：真实 `LIBERO` (`libero_spatial`，EGL GPU 离屏渲染，官方初始状态集 + 10 步物体沉降预热，`max_steps=220`)

---

## 一、Gate #1 里程碑实验：零假开关 + 零手工动力学系数（160 局真实 4090D 严苛评测）

> **严格科研诚信协议（Stage 1 完成后）**：
> - **永久移除所有扰动关闭开关**：持续动力学/执行器漂移从 $t=0$ 一直持续到整局结束，触发恢复时**绝不关闭扰动**，必须由在线前馈补偿真正在物理上抵消。
> - **零手工机器人物理常量**：使用 [arx_dynamics.py](../../src/pi05_agent_application/pi05_agent_application/arx_dynamics.py) 的多步 `ARXDynamicsObserver`（`L=3, W=8`）从正常标定轨迹全自动辨识相位滞后、直流增益与马氏创新协方差（零硬编码增益/滞后/轴屏蔽）。
> - **严格无泄漏划分**：校准集使用每任务 `init_states[0..2]`（共 15 条轨迹，Mondrian 按任务分组校准 Bonferroni 共形界）；测试集使用完全不重叠的 `init_states[5, 6]`（每个 `(task, pert)` 连续执行 Ep 1 → Ep 2，验证跨局自适应迁移）。
> - **实验规模**：`libero_spatial` Task 0–4 × 4 工况（`none` / `action_bias (-0.35, +0.30)` / `gain_drop (0.28x)` / `mujoco_damping (25x)`）× 2 连续局 × 4 方法 = **160 局完整实测**（原始日志与 GIF 存于本地 `results/gate1_libero_spatial_real/`）。

### 1.1 总表（Gate #1，N = 40 局/方法，总计 160 局，零假开关）

| Method | N | Overall SR (%) | Subgoal (%) | Overall FA (%) | Missed Fail (%) | Recovery (%) | Avg Steps | VLM Calls | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Pure_VLA_OpenLoop` | 40 | 32.5 | 49.4 | 0.0 | 57.5 | 0.0 | 190.53 | 0.00 | 14853.6 |
| `2_Global_Conformal_NoDistill` | 40 | 25.0 | 56.2 | 2.5 | 17.5 | 4.8 | 195.85 | 0.03 | 15493.6 |
| `3_Mondrian_Conformal_NoDistill` | 40 | 22.5 | 58.1 | 7.5 | 7.5 | 7.1 | 198.30 | 0.03 | 15689.4 |
| **`4_Ours_Mondrian_ARX_Distill`** | **40** | **47.5 (+15.0)** | **70.6** | **5.0** | **2.5** | **30.4** | **174.62** | **0.03** | **14174.5** |

### 1.2 分工况拆解与跨局自适应迁移（Ep 1 → Ep 2）

| 工况（持续生效、绝不关闭） | `1_Pure_VLA_OpenLoop` | `2_Global_NoDistill` | `3_Mondrian_NoDistill` | **`4_Ours_Mondrian_ARX_Distill`** |
| --- | ---: | ---: | ---: | ---: |
| `none`（无扰动，held-out `init_states[5,6]`） | 6/10 (60.0%) | 6/10 (60.0%) | 5/10 (50.0%) | 4/10 (40.0%，FA=2/10) |
| **`action_bias`（持续 `(-0.35, +0.30)` 偏移）** | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | **`5/10 (50.0%)`**（Ep1: 3/5, Ep2: 2/5） |
| **`gain_drop`（持续 `0.28x` 增益衰减）** | 0/10 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | **`5/10 (50.0%)`**（**Ep1: 1/5 → Ep2: 4/5!**） |
| `mujoco_damping`（`dof_damping × 25`） | 7/10 (70.0%) | 4/10 (40.0%) | 4/10 (40.0%) | 5/10 (50.0%) |
| **`action_bias + gain_drop` 合并（N=20/法）** | **0/20 (0.0%)** | **0/20 (0.0%)** | **0/20 (0.0%)** | **`10/20 (50.0%, +50.0% 绝对提升!)`** |

**Gate #1 核心实证结论与客观诊断**：
1. **真实持续物理扰动救活成立（无任何作弊开关）**：在 `action_bias` 与 `gain_drop` 两类使冻结 VLA 与不蒸馏基线全军覆没（**0/20**）的持续硬件漂移下，`4_Ours_Mondrian_ARX_Distill` 纯靠在线 `ARXDynamicsObserver` 反演 + `ResidualActionAdapter` 仿射前馈补偿救活 **10/20（50.0%）**，已恢复冻结策略自身在 held-out 初始状态上 60% 无扰动上限的 ~**83%**。
2. **跨局零重训迁移成立**：在持续 `0.28x` `gain_drop` 下，**Ep 1** 在线辨识并蒸馏出反增益后成功率 `1/5 (20%)`、触发率 `5/5 (100%)`；到了 **Ep 2**（全新初始位姿 `init_state[6]`，保持已蒸馏的轻量仿射适配器），成功率直接跃升至 **`4/5 (80%)`**，同时中断触发率从 `100%` 骤降至 **`2/5 (40%)`**。
3. **Task 0 实拍视频校验通过**：经 `libero_eval.jsonl` 逐行核验，`t0-ep1-action_bias` 上 3 个基线全部 220 步超时失败（`SR=False`），而 `4_Ours_Mondrian_ARX_Distill` 仅用 **87 步**直接成功完成抓取与放置（`SR=True`，见 `results/gate1_libero_spatial_real/demo_4_Ours_Mondrian_ARX_Distill_t0_action_bias.gif`）。
4. **客观暴露的两个工程问题（已纳入 Stage 2/3 修复）**：
   - **`cal_init_states=3` 样本量过小**：每组 Mondrian 分层仅 $n=3$ 时，有限样本分位数下界为 $1/(3+1)=25\%$，导致 `none` 上出现 `2/10` 误报；Stage 2 将提升至 `10 tasks × 5 cal_init_states`（$n=50$）以收紧条件误报界并绘制完整对角校准曲线。
   - **`dof_damping × 25` 被 robosuite OSC PD 内部力矩抵消**：`Pure_VLA` 在 25 倍阻尼下仍有 `70%` SR（因 Panda PD 控制器自动增大输出力矩）；Stage 2/3 已在 [env_adapter.py](../../src/pi05_agent_benchmarks/pi05_agent_benchmarks/env_adapter.py) 新增真实 MuJoCo **`actuator_forcerange` 力矩饱和故障（`mujoco_torque_cap`）**，模拟电机欠压/降额，PD 控制器无法靠硬拉电流绕过。

---

## 二、早期探索与真实 GPU 闭环调试中发现的 6 个关键物理与统计现象（高论文价值）

> 注：下述历史 Run 1–3 为 Stage 1 重构前的早期调试记录（当时 `lighting_shift`/`contact_jam` 仍含演示级状态复位，**不再作为论文主结论**；论文主结论严格以第一节 Gate #1 及后续 Stage 2/3 零假开关实验为准）。但调试中发现的 6 个真实 GPU/物理机制已全部沉淀至当前主干代码：

在将双系统框架从合成环境首次迁入真实 RTX 4090D + `LIBERO` 后，我们实测发现了 6 个仅在真实物理/神经网络闭环中才会暴露的核心机制，并全部完成代码级根治：

1. **流匹配多模态动作平均陷阱（Multimodal Action Averaging Trap）**：
   - `SmolVLA` 是流匹配多模态策略；若直接将多样本采样 `chunks[0..M-1]` 逐维平均下发，会模糊抓取轨与 `[-1, +1]` 离散夹爪边界，使无扰动成功率从 **90–100% 暴跌至 0%**。
   - **修复**（[server.py](../../src/pi05_agent_runtime/pi05_agent_runtime/server.py)）：全部 $M$ 个样本仅用于计算 `action_variance` 不确定性，**执行层严格下发清晰的单模态首样本 `chunks[0]`**。
2. **异步预取块边界与夹爪离散保护**：
   - 后台预取提前返回时不能中途截断当前 10 步动作块，也不能对离散夹爪维做时间集成平滑。
   - **修复**（[async_executor.py](../../src/pi05_agent_runtime/pi05_agent_runtime/async_executor.py)）：仅在块末步平滑切换预取块，且仅混合连续位姿维 `0..5`，夹爪维保持严格离散。
3. **分模态 Bonferroni 共形界 + 持久性对齐轨迹上确界（Persistence-Aligned Bonferroni Conformal Calibration）**：
   - Run 1–2 使用全局标量加和阈值时，`action_variance` 偶发单步尖峰将全局阈值拉高至 `q_hat = 13.7`，淹没了纯本体故障 `contact_jam`（漏检率 100%）。
   - **修复**（[conformal_arbitrator.py](../../src/pi05_agent_application/pi05_agent_application/conformal_arbitrator.py)）：对每个活跃模态独立校准对齐于连续步数 $m$ 的轨迹上确界分位数 $\hat{q}_k = \text{Quantile}_{1-\alpha/K}(\{\max_t \min_{j=0..m-1} c^{(i)}_{t-j,k}\})$，在严格维持有限样本误报界 $\mathbb{P}(\text{FA}) \le \alpha$ 的同时彻底消除跨模态淹没。
4. **校准集纯净性（Verified Nominal Calibration Set）**：
   - 全 10 任务校准中，基础策略自身在少数难题上可能无扰动失败卡死；若把失败卡死轨迹混入 $\mathcal{D}_{\text{cal}}$，会直接污染 `proprio_residual` 阈值。
   - **修复**（[run_libero_dual_system.py](../../scripts/run_libero_dual_system.py)）：严格仅保留验证成功的正常轨迹进入 $\mathcal{D}_{\text{cal}}$（本轮全 10 任务中 9/10 通过并用于校准）。
5. **20 Hz Panda `OSC_POSE` 二阶惯性相位滞后与正交漂移分解**：
   - 实测真实 Panda `OSC_POSE` 存在约 **2 步（100 ms）** 的控制-位移相位滞后（$u_{t-2} \to \Delta x_t$）及稳态自由空间增益 `(0.0119, 0.0128, 0.0113) m/unit`。
   - **修复**：引入 2 步相位对齐的自由空间最小二乘增益自标定、8 步相干窗口正交横向漂移 + 门控前向卡阻分解，以及向下 `-Z` 桌面刚性法向接触屏蔽，避免抓取桌面接触误注入虚假 Z 轴偏置。
6. **LeRobot v0.4 权重零拷贝兼容 + 滑动 EMA 视觉参考**：
   - 在 `LeRobotVLAPolicyBackend` 中自动过滤新版 `config.json` 字段并加载 `*normalizer_processor.safetensors`；`VisualDriftEstimator` 启用 `ema_alpha=0.25` 滑动视觉参考，消除机械臂正常运动导致的视觉漂移误报。

---

## 三、早期探索实验留档（Run 3，全 10 任务 120 局，Stage 1 重构前）

> **注意**：本节记录 Stage 1 之前早期实验结果（`lighting_shift`/`contact_jam` 尚含状态复位开关，仅保留作工程演进档案；论文主表严格使用第一节 Gate #1 及后续 Stage 2/3 零假开关实验）。配置：`libero_spatial` Task 0–9 × 4 工况 × 3 方法 = 120 局。

### 3.1 早期总表（Run 3，N = 40 局/方法）

| Method | N | Overall SR (%) | Perturbed SR (%) | Subgoal (%) | Nominal FA (%) | Overall FA (%) | Missed Fail (%) | Avg Steps | VLM Calls | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Pure_VLA_OpenLoop` | 40 | 22.5 (9/40) | 0.0 (0/30) | 41.9 | 0.0 | 0.0 | 75.0 | 196.4 | 0.00 | 14603.1 |
| **`2_Ours_Conformal_NoDistill`** | **40** | **57.5 (+35.0)** | **46.7 (14/30)** | **74.4** | 20.0 (2/10) | 5.0 | 15.0 | **162.8** | 0.35 | 12907.5 |
| **`3_Ours_Full_ClosedLoop_Distill`** | **40** | **55.0 (+32.5)** | **46.7 (14/30)** | **73.8** | **10.0 (1/10)** | **2.5** | **12.5** | 164.0 | 0.38 | **12511.2 (-14.3%)** |

### 3.2 早期全 10 任务分工况拆解（Run 3）

| 工况 | `1_Pure_VLA_OpenLoop` (SR / 触发率) | `2_Ours_Conformal_NoDistill` (SR / 触发率 / 主归因) | `3_Ours_Full_ClosedLoop_Distill` (SR / 触发率 / 主归因) |
| --- | --- | --- | --- |
| **`none`（干净无扰动）** | **90.0%** (9/10) / 0% | **90.0%** (9/10) / 20% 误报 | **80.0%** (8/10) / **10% 误报（严格贴合 $\alpha=0.10$）** |
| **`lighting_shift`（暗光+中心遮挡）** | 0.0% (0/10) / 0% | **80.0%** (8/10) / **100%** (`PERCEPTION_SHIFT` 10/10) | **90.0%** (9/10, **126.4 步持平无扰动上限!**) / **100%** (`PERCEPTION_SHIFT` 10/10) |
| **`contact_jam`（95% 机械卡滞）** | 0.0% (0/10) / 0% | **60.0%** (6/10) / **70%** (`CONTACT_OR_PROPRIO_FAULT` 6/7) | **50.0%** (5/10) / **70%** (`CONTACT_OR_PROPRIO_FAULT` 6/7) |
| **`action_bias`（持续 `(-0.35,+0.30)` 漂移）** | 0.0% (0/10) / 0% | 0.0% (0/10) / **70%** (`CONTACT_OR_PROPRIO_FAULT` 5/7) | 0.0% (0/10)* / **80%** (`CONTACT_OR_PROPRIO_FAULT` 6/8) |

> \* **单任务同分布校准对照（Within-Task Control Experiment，Task 0 `action_bias`）**：当共形包络按单任务校准（消除跨任务接触阻力异质性）时，`3_Ours_Full_ClosedLoop_Distill` 在第 **27 步**即精准触发 `CONTACT_OR_PROPRIO_FAULT`，一次在线蒸馏出反偏置残差 `(+0.2709, -0.3019, +0.1521)`，**0 次 VLM 调用、仅 94 步（9.84s，与无扰动 90 步完全持平）直接 `SR=True` 救活**！

---

## 四、历史迭代演进对比（从 Run 1 到 Gate #1 零假开关）

| 实验批次 | 任务规模 | 核心方法演进 | `Pure_VLA` SR | `Ours` 最佳 SR | 关键验证突破 |
| --- | --- | --- | ---: | ---: | --- |
| **Run 1** (`v1`, legacy) | Task 0–4 (45 局) | 单模态采样修复 + 全局加和共形界 | 33.3% | 66.7% | 定位流匹配多模态动作平均陷阱 |
| **Run 3** (`10tasks_final`, legacy) | Task 0–9 (120 局) | Bonferroni 分模态共形界 + 纯净校准集 | 22.5% | 57.5% | 验证跨任务异质性瓶颈（催生 Mondrian 校准） |
| **Gate #1** (`gate1_real`, **零假开关**) | **Task 0–4 × 2 连续局 (160 局)** | **零假开关 + 零手工系数 `ARX(L=3,W=8)` + Mondrian Bonferroni + 仿射残差蒸馏** | **32.5%** (`0/20` on bias+gain) | **47.5%** (**`10/20 = 50.0%`** on bias+gain) | **持续 `gain_drop` Ep1 `20%` → Ep2 `80%`，Task 0 `action_bias` 87 步实拍救活** |

---

## 五、Stage 2 / Stage 3 下一步实测规划（已在本地完成代码就绪）

1. **Stage 2（`bash scripts/autodl_run_stage2_3.sh stage2`）**：
   - `LIBERO-Spatial` 全 10 任务 × 5 校准初始状态（$n=50$）绘制严格对角校准曲线；
   - 替换 `mujoco_damping` 为真实 MuJoCo 力矩饱和故障 `mujoco_torque_cap`（`actuator_forcerange × 0.28`）；
   - 加入未校准固定阈值强基线 `1b_Fixed_Threshold_Heuristic` 与全 5 工具 `TabletopRUAAgent`。
2. **Stage 3（`bash scripts/autodl_run_stage2_3.sh stage3_libero10` / `stage3_liberopro`）**：
   - 在 48 GB RTX 4090D 上同机启动本地 vLLM `Qwen2.5-VL-7B-Instruct`（`ENABLE_VLM=1`），接入双视角截图的 5 工具 `OpenAIMultimodalVLMToolPolicy`；
   - 在 `LIBERO-10` 长程自然失败任务与 `LIBERO-PRO` 持久化 OOD 套件上对比 `1_Pure_VLA_OpenLoop`、`1b_Fixed_Threshold_Heuristic`、`4_Ours_Mondrian_ARX_RUA` 与 `5_Always_On_Periodic_VLM`，产出完整的 **SR vs. VLM Calls Pareto 前沿**。

---

- Gate #1 本地原始实验日志、LOO 标定图与 Task 0 对比动图：`results/gate1_libero_spatial_real/`（`.gitignore` 已忽略大文件，不入库）
- 返回文档总目录：[docs/README.md](../README.md) · 论文提案框架：[05_paper_proposal_draft.md](./05_paper_proposal_draft.md)
