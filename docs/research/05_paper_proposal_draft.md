# 顶会/顶刊论文初期框架与高竞争力创新点提案

> **目标投稿档次**：CoRL / RSS / ICRA / CVPR / NeurIPS / IEEE T-RO / RA-L  
> **锁定实验基准**：主榜 **`LIBERO` & `LIBERO-Pro 2.0`**（含静/动态扰动与长程任务）+ 副榜 **`RoboCasa`**（MuJoCo 家庭长程移动操作）

---

## 一、审稿人视角自检：为什么普通工程点撑不起顶会？

先明确避开“工程包装成论文”的陷阱：
- ❌ **只讲“RGB-D 高度/长宽比阈值 + 多帧确认”** → 审稿人批评：*Heuristic rules，无法泛化到未知形状物体。*
- ❌ **只讲“指数衰减记忆 + 找不到就作废”** → 审稿人批评：*Incremental engineering，缺乏理论深度。*
- ❌ **只讲“检测卡死就重试 VLA”** → 审稿人批评：*Simple wrapper，何时中断、如何归因没有 principled formulation。*

**顶会/顶刊级论文的共同特征**：用一个**统一、有理论支撑或全新范式的核心机制**，解决一个领域公认的尖锐痛点，且不依赖脆弱的手工硬阈值。

---

## 二、三大顶会级核心创新点候选（主推方案 A+B 融合）

### 方案 A（主推理论主干）：冻结大模型底座 + 超轻量自适应桥接的共形双系统仲裁
**Conformal Risk-Controlled Arbitration, Fast-Weight Residual Distillation & Async Safety Execution for Dual-System RUA+VLA**

* **尖锐科学问题（为什么纯“免重训 Training-Free”有上限？）**：
  - 双系统（System 1 高频 VLA + System 2 慢速 RUA）何时相信 VLA、何时中断并移交 RUA？手工阈值在 `LIBERO-Pro 2.0` 的静/动态运行时扰动下极易崩溃。
  - 更进一步，**纯 Training-Free 方法存在四大公认短板**：① 均匀对所有时间步计分，容易对非关键自由空间步过敏感，而在真正决定成败的接触/抓取关键态漏检（DiVeR）；② 只“止血不长记性”，同类扰动每次都要重复唤醒慢速 System 2，无法突破冻结 VLA 的零支持（Zero-Support）能力上限；③ Client-Server 推理与长程校验引入的网络/计算延迟导致动作脱节与震荡（VLALagBench）。
* **核心理论与架构方法（Frozen-Backbone + Ultra-Lightweight Adaptive Bridge，单卡 3060 / Colab 可完整复现）**：
  1. **改进 1 — 四模态决策关键态轻量验证器 + 轨迹级/ACI 共形仲裁（`DecisionCriticalScorer` + `ConformalArbitrator`）**：
     - 联合四路互补信号：视觉特征余弦漂移 $s_{\text{vis}}(t)$（`VisualDriftEstimator`）、VLA 多样本动作方差 $s_{\text{act}}(t)$、3D 预测-观测残差 $s_{\text{3D}}(t)$ 与**零额外传感器本体/接触跟踪残差** $s_{\text{prop}}(t)$（`compute_proprio_residual()`，捕获卡滞与滑脱）；在**独立训练集**上用不足 1K 参数的决策关键态加权岭回归学习非负模态权重（参考 DiVeR `arXiv:2610.04933`）；
     - 针对机器人序列控制中步间时间相关破坏 i.i.d. 假设的经典质疑，提供**轨迹级极大值共形标定**（`calibrate_episodes()`，$\max_t S_t$ 在轨迹间天然满足严格可交换性）、**Vovk-Shafer 幂鞅**（`mode="martingale"`）以及**非平稳自适应共形推断**（`mode="aci"`，$\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$），并支持四类最小代价分层归因恢复（视角/VLM 复核、轨迹回退、3D 场景图重规划、柔顺松爪重抓）。
  2. **改进 2 — 语义原型门控 + 共形安全回滚的快权重残差蒸馏（`ResidualActionAdapter` + `/v1/vla/distill` & `/v1/vla/feedback`）**：
     - 冻结 VLA/VLM 大模型主干参数，仅在动作输出端挂载超轻量快权重残差头 $a_t = a_{\text{VLA}} + \beta(z)\cdot \text{clip}(W_k [\phi_t, 1], \delta_{\max})$（参考 TTT-RM `arXiv:2610.04701`）。
     - 门控 $\beta(z)$ 由**语义/表征原型余弦相似度**、样本爬坡与置信度三者乘积决定：支持同义改写指令间平滑泛化，同时对无关任务严格保持 $\beta=0$（零遗忘）；若激活残差后仍触发共形中断，闭环总控自动经 `/v1/vla/feedback` 触发**共形安全回滚（Safe Conformal Rollback）**，迅速降权回退至 0。
  3. **改进 3 — 端到端异步重叠闭环总控与亚毫秒物理安全滤器（`DualSystemClosedLoopController` + `AsyncChunkExecutor` + `PhysicsSafetyFilter`）**：
     - 统一串联后台预取时间集成、块内每步共形实时中断（`should_continue` 钩子）、System 2 分层归因恢复、自动残差蒸馏与安全回滚，外加亚毫秒速度/旋转/加速度物理安全盾。

### 方案 B（已融合进核心评分）：预测编码 3D 场景图残差（Predictive-Coding 3D Residual）
* **科学问题**：如何摆脱为每个技能手写后置条件规则，让机器人对任意未见任务自动判断“执行后物理世界是否偏离了预期”？
* **核心方法**：在执行技能前，由 3D 场景图生成预期后置状态 `ExpectedPostState`（预期 3D 位姿、可见性、持握状态）；执行后通过 `compute_3d_residual()` 计算无量纲几何-拓扑残差，并直接输入 `ConformalArbitrator`，自动定位偏离来源。

### 方案 C（已融合进改进 2）：测试时经验自进化（Test-Time Self-Evolution）
* **科学问题**：现有 RUA 都是无状态静态推理，在重复部署中反复踩相同的物理坑。
* **核心方法**：结合 3D 场景图失效记忆与 `ResidualActionAdapter` 在线残差蒸馏，无需反向传播重训大模型，即可画出随部署轮数持续降低 RUA 干预率、提升成功率的 **Test-Time Evolution 曲线**。

> **最终拍板组合**：**「冻结大底座 + 超轻量自适应桥接（Frozen-Backbone + Lightweight Adaptive Bridge）」**——核心为 **决策关键态共形鞅仲裁（改进 1）+ 3D 预测-观测残差 + System 2→1 快权重残差蒸馏（改进 2）+ 异步重叠执行与物理安全滤器（改进 3）**。既完整保留**分布无关有限样本理论界（Theorem 1）**，又正面补齐了纯 Training-Free 的四大工程与理论短板，且仍可在单张 RTX 3060 / Colab GPU 上低成本跑通。

---

## 二点五、总体双系统架构图（Method 核心图，杜绝“四层套娃”）

**架构边界声明（回应审稿人常见质疑）**：
- **核心创新在算法与理论，不在“多画一层框”**：外层沿用清晰的双系统分工（System 2 + System 1），核心贡献是中间毫秒级、带分布无关统计安全界（Theorem 1）的 **Conformal Arbitrator + 3D 残差归因恢复机制**。
- **零冗余（非四层套娃）**：当底层 System 1 接入 $\pi_{0.5}$ 时，**关闭/绕过其自带的高层子任务规划头**，仅调用其底层 `VLM + Action Expert` 执行原子短指令（或直接使用 `SmolVLA` / `OpenVLA-OFT`）；中间仲裁门控是纯数学统计模块（$< 2\text{ ms}$），不是第三个大模型。

```mermaid
flowchart TD
    User["自然语言长程指令 (User Goal)"] --> S2

    subgraph S2["System 2: RUA 顶层慢思考大脑 (~0.2-1 Hz, 按需唤醒)"]
        LLM["LLM / VLM ReAct 编排器"]
        SG["动态 3D 场景图记忆 (Dynamic 3D Scene Graph)"]
        Pred["预期后置 3D 状态预测 (ExpectedPostState)"]
        LLM <--> SG
        LLM --> Pred
    end

    S2 -->|"1. 显式几何任务: 导航 / 3D扫描 / 查记忆"| Tools["标准工具集 (Nav / RGB-D Scan / Memory)"]
    S2 -->|"2. 精细接触任务: 下发原子子指令"| Arb
    S2 -.->|"改进2: 恢复成功轨迹蒸馏 (POST /v1/vla/distill)"| Res

    subgraph Arb["毫秒级共形仲裁门控 (Conformal Arbitrator, <2ms, 非大模型)"]
        Score["改进1: DecisionCriticalScorer 关键态加权非一致性分数"]
        Mart["严格留出在线共形 / E-Value 鞅检验 (M_t <= 1/alpha ?)"]
        Attr["分层故障归因 (感知 / 轨迹 / 3D拓扑)"]
        Score --> Mart
        Mart -->|"越界 (M_t >= 1/alpha): 刹车中断"| Attr
    end

    Pred -.->|"预期 3D 状态"| Score
    Mart -->|"正常 (M_t < 1/alpha): 放行高频自主执行"| S1

    subgraph S1["System 1: 冻结 VLA + 超轻量残差与异步安全执行 (10-50 Hz)"]
        VLA["冻结 VLA 底座 (SmolVLA / OpenVLA / π0.5 底层)"]
        Res["改进2: ResidualActionAdapter (a = a_VLA + beta * delta)"]
        Async["改进3: AsyncChunkExecutor 后台预取 + PhysicsSafetyFilter"]
        Ctrl["物理机器人 / MuJoCo / LIBERO / RoboCasa"]
        VLA --> Res --> Async --> Ctrl
    end

    Ctrl -->|"实时 RGB-D 观测 + 本体状态 + 多样本动作方差"| Score
    Tools --> Ctrl
    Attr -->|"最小代价恢复指令 + 失败诊断报告"| S2
```

---

## 三、论文初期框架（8 页顶会标准结构）

### Title（暂定方向）
*Conformal-Verified Dual-System Robot-Use Agents: Distribution-Free Risk Arbitration and Hierarchical Recovery under Runtime Perturbations*

### 1. Abstract & Introduction（约 1.5 页）
- **背景与矛盾**：纯 VLA 擅长高频控制但面对长程任务与运行时扰动（`LIBERO-Pro 2.0` 平均暴跌 26.5%）脆弱且无恢复能力；纯 RUA 擅长高层推理但延迟高、易受 2D 幻觉误导。
- **核心切入点**：现有双系统仅靠手工阈值或开环拼接，缺乏对未知扰动的统计风险保证与结构化归因恢复。
- **核心贡献（3 条）**：
  1. 提出统一的 **3D 预测-观测残差 + VLA 不确定性** 非一致性建模，消除脆弱的手工形状/距离硬阈值；
  2. 提出基于**序贯共形风险控制（Sequential Conformal / E-Value Arbitration）**的免重训双系统仲裁机制，给出有限样本分布无关漏检风险上界，并自然统一 Fast-Slow 按需唤醒；
  3. 构建面向 `LIBERO-Pro 2.0` 与 `RoboCasa` 的分层归因恢复协议与开源模块化 Harness，在强扰动与长程移动操作中显著超越纯 VLA、纯 RUA 及现有启发式双系统。

### 2. Related Work（约 0.8 页，直接复用 `03_rua_literature_review.md`）
- Vision-Language-Action Models & Robustness（OpenVLA, SmolVLA, $\pi_0/\pi_{0.5}$, LIBERO-Pro 2.0, LIBERO-Recover）
- Robot-Use Agents & Tool Harnesses（OpenRUA, uni-robot-agent, Fast-RUA, SpecRUA, Unified-RUA）
- Uncertainty Quantification & Conformal Prediction in Robotics（SentryVLA, Conformal Safety Bounds）

### 3. Problem Formulation（约 0.7 页）
- 定义双系统 POMDP 交互过程：高层符号/3D 场景图状态 $\mathcal{G}_t$、底层连续控制策略 $\pi_{\text{VLA}}$、运行时扰动分布 $\mathcal{P}_{\text{shift}}$（静态干扰物 + 动态环境变化 + 传感器退化）。
- 定义双目标优化：在严格满足漏检失败风险上界 $\mathbb{P}(\text{Missed Failure}) \le \alpha$ 的前提下，最小化端到端任务墙钟延迟与慢速 System 2 调用次数。

### 4. Methodology（约 2.4 页）
- **4.1 Dynamic 3D Scene Graph & Predictive-Coding Residual**（`scene_graph.py` + `ExpectedPostState` + `compute_3d_residual()`）
- **4.2 Decision-Critical Learned Nonconformity & Conformal Martingale Arbitrator**（改进 1：`DecisionCriticalScorer` 独立训练 + 严格留出 `ConformalArbitrator` 标定、Vovk-Shafer 幂鞅检验与 Theorem 1 有限样本界）
- **4.3 Attribution-Guided Minimal-Intervention Recovery & Fast-Weight Residual Distillation**（改进 2：三层归因恢复策略 + `ResidualActionAdapter` 在线快权重残差蒸馏，门控 $\beta=0$ 零遗忘）
- **4.4 Asynchronous Chunk Prefetching & Sub-ms Physics Safety Filter**（改进 3：`AsyncChunkExecutor` 后台预取时间集成 + `PhysicsSafetyFilter` 速度/加速度物理盾）

### 5. Experiments（约 2.3 页）
- **5.1 Benchmarks & Implementation Details**
  - **主榜：`LIBERO`（Spatial / Object / Goal / Long）+ `LIBERO-Pro 2.0`**（重点评测静态干扰物 + 动态运行扰动）
  - **副榜：`RoboCasa`**（长程厨房移动操作：拿放、开柜/抽屉、动态重排）
  - **System 1 底座**：`SmolVLA` / `OpenVLA-OFT`（经 `pi05_agent_runtime` Client-Server 架构解耦调用）；**System 2 底座**：开源 Qwen-VL / 商用 VLM。
- **5.2 Main Results（Table 1 & Table 2）**
  - 对比：纯 VLA、固定阈值双系统、Split Conformal（无归因）、Ours（Martingale + 归因）、Ours Full（+ 关键态学习验证器 + 在线残差蒸馏）。
- **5.3 Calibration, Risk-Latency Pareto & Test-Time Evolution（核心亮点图！）**
  - ① 标定验证图：随 $\alpha$ 变化，**实测误报/漏检率严格贴合理论红线 $y=\alpha$**；
  - ② Test-Time Evolution 曲线：随着部署轮数增加，残差蒸馏持续降低 System 2 唤醒次数与平均延迟；
  - ③ 同步 vs 异步重叠执行（`AsyncChunkExecutor`）停顿延迟对比表。
- **5.4 Ablation Studies（Table 3）**
  - 拆解：去掉关键态学习权重 / 去掉 3D 残差 / 去掉 VLA 多样本方差 / 去掉归因直接全量重来 / 去掉残差蒸馏 / 去掉异步预取与安全滤器。
- **5.5 Qualitative Case Studies**
  - 展示 `LIBERO-Pro 2.0` 运行时扰动中断与归因恢复、以及 `RoboCasa` 动态挪动物体后的场景图失效重规划连环图。

### 6. Limitations & Conclusion（约 0.5 页）
- 坦诚讨论极端高频接触力控失败（无触觉传感器时纯视觉监测的盲区）与未来向真机双臂拓展。

---

## 四、从当前仓库到论文实验的落地映射

| 论文核心模块 | 仓库对应位置 | 当前状态 | 下一步实操 |
| --- | --- | --- | --- |
| Dynamic 3D Scene Graph & Predictive Residual | `pi05_agent_application/scene_graph.py`, `conformal_arbitrator.py` | ✅ 已实现 | 接入 LIBERO / RoboCasa 真实物体位姿与 RGB-D 观测 |
| 改进 1：决策关键态验证器 + 共形鞅仲裁 | `pi05_agent_application/conformal_arbitrator.py` | ✅ 已实现（含严格留出标定） | 在真实 GPU Rollout 上采集标定集验证 Theorem 1 |
| 改进 2：System 2→1 快权重残差蒸馏 | `pi05_agent_runtime/residual_adapter.py`, `server.py` (`/v1/vla/distill`) | ✅ 已实现 | 在真实重复扰动任务中采集多轮自进化曲线 |
| 改进 3：异步重叠动作块与物理安全盾 | `pi05_agent_runtime/async_executor.py` | ✅ 已实现 | 与真实 `SmolVLA` GPU 服务端联调测端到端延迟 |
| LIBERO & RoboCasa 统一基准适配层 | `src/pi05_agent_benchmarks/pi05_agent_benchmarks/env_adapter.py` | ✅ 统一协议完成 | 在 GPU 机器安装 `libero`/`robocasa` 后直接挂接实跑 |
| 批量评测、JSONL 落盘与图表自动生成 | `src/pi05_agent_benchmarks/pi05_agent_benchmarks/metrics.py`, `scripts/run_eval_benchmark.py` | ✅ 已实现（含合成压力测试） | 切换为真实 LIBERO-Pro 2.0 / RoboCasa 评测循环 |

---

## 五、核心参考文献与开源资源链接

- **RUA 代表作**：
  - OpenRUA: [arXiv:2610.02459](https://arxiv.org/abs/2610.02459)
  - Democratizing Robot-Use Agents (`uni-robot-agent`): [arXiv:2611.01560](https://arxiv.org/abs/2611.01560)
- **VLA、测试时自适应与可靠性**：
  - SmolVLA: [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) · [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
  - $\pi_{0.5}$: [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) · $\pi_0$: [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)
  - OpenVLA: [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)
  - DiVeR（决策关键态验证器）: [arXiv:2610.04933](https://arxiv.org/abs/2610.04933)
  - TTT-RM（测试时自适应验证）: [arXiv:2610.04701](https://arxiv.org/abs/2610.04701)
  - RA-VLA（检索增强 VLA）: [arXiv:2608.25585](https://arxiv.org/abs/2608.25585)
- **共形预测与不确定性量化**：
  - A Gentle Introduction to Conformal Prediction (Angelopoulos & Bates): [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
  - Evaluating Uncertainty and Quality of VLA-enabled Robots: [arXiv:2507.17049](https://arxiv.org/abs/2507.17049)
- **锁定实验基准**：
  - [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) · [LIBERO-X](https://arxiv.org/abs/2602.06556) · [RoboCasa](https://github.com/robocasa/robocasa)
- **关联内部文档**：[RUA 文献综述](./03_rua_literature_review.md) · [Benchmark 选型指南](./04_benchmarks_guide.md) · [共形与实验方法论](../study/05_conformal_uncertainty_and_paper_craft.md)
