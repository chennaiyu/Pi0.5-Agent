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

### 方案 A（主推理论主干）：在线共形风险控制驱动的 RUA ↔ VLA 双系统仲裁
**Conformal Risk-Controlled Arbitration & Attribution for Dual-System RUA+VLA**

* **尖锐科学问题**：双系统（System 1 高频 VLA + System 2 慢速 RUA）何时相信 VLA、何时中断并移交 RUA？现有方法全靠手工经验阈值，在 `LIBERO-Pro 2.0` 的 42 种静/动态运行时扰动下阈值崩溃——阈值过严则频繁中断慢如蜗牛，阈值过松则漏检导致任务失败。
* **核心理论方法（Training-Free，单卡可做）**：
  1. **多模态非一致性分数（Multimodal Nonconformity Score）**：联合 System 1 VLA 的动作分布不稳定度/隐表征偏离度 $s_{\text{act}}(t)$ 与 3D 物理预期-观测残差 $s_{\text{3D}}(t)$，构造统一风险分数 $S_t = \phi(s_{\text{act}}(t), s_{\text{3D}}(t))$。
  2. **序贯共形检验 / E-Value 鞅风险界（Sequential Conformal / E-Value Arbitrator）**：仅需少量标定轨迹（Calibration Rollouts，**无需重训 VLA 或 VLM**），即可在任意未知分布漂移下给出**分布无关的有限样本统计保证（Distribution-Free Finite-Sample Risk Bound）**，将漏检风险控制在用户给定 $\alpha$ 以下，并自适应决定 Fast-Slow 唤醒时机。
  3. **最小代价分层归因恢复（Minimal-Intervention Hierarchical Recovery）**：触发中断后，通过分量归因（感知残差主导 vs 动作不确定性主导 vs 拓扑关系冲突）精准路由到最小代价恢复动作——① 局部视角微调（Perception）、② 短期回退重置（Trajectory Backtrack）、③ 3D 场景图更新与 RUA 子目标重规划（Symbolic Replan）。

### 方案 B（可独立成篇，或与方案 A 强强融合）：预测编码 3D 场景图残差（Predictive-Coding 3D Residual）
* **科学问题**：如何摆脱为每个技能手写后置条件规则，让机器人对任意未见任务自动判断“执行后物理世界是否偏离了预期”？
* **核心方法**：在执行技能前，由 3D 场景图 + 轻量前向物理状态预测器生成预期 3D 场景变换 $\hat{\mathcal{G}}_{t+1}$；执行后将真实 RGB-D 观测重建的 $\mathcal{G}_{t+1}$ 与之做几何-语义双向残差计算，自动定位偏离的物体与关系边，并基于**预期信息增益（Expected Information Gain, EIG）**选择最优下一步观察视角。

### 方案 C（偏 Continual / Test-Time Evolution 路线）：测试时物理经验自进化 RUA
* **科学问题**：现有 RUA（OpenRUA / uni-robot-agent）都是无状态静态推理，在重复部署中反复踩相同的物理坑（光照、遮挡、抓取偏置），无法从失败恢复中在线变强。
* **核心方法**：把失败恢复轨迹在线蒸馏为可检索的**结构化物理约束记忆（Procedural Failure Priors）**，在测试时无梯度（Gradient-Free）注入 RUA 工具参数与 VLA 子目标条件，画出随部署轮数持续提升成功率、持续降低步数的 **Test-Time Evolution 曲线**。

> **建议拍板组合**：以 **「方案 A（在线共形风险控制双系统仲裁）+ 方案 B 的 3D 预测-观测残差作为核心非一致性分数」** 为论文主线。既有严格的**统计安全理论界（顶刊 T-RO / CoRL / RSS 杀手锏）**，又有通用的 **3D 场景图物理可解释性**，且完全 **Training-Free**（适配单卡 3060 / 云端单张 4090）。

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
        Pred["预期后置 3D 状态预测 (Expected Post-State)"]
        LLM <--> SG
        LLM --> Pred
    end

    S2 -->|"1. 显式几何任务: 导航 / 3D扫描 / 查记忆"| Tools["标准工具集 (Nav / RGB-D Scan / Memory)"]
    S2 -->|"2. 精细接触任务: 下发原子子指令"| Arb

    subgraph Arb["毫秒级共形仲裁门控 (Conformal Arbitrator, <2ms, 非大模型)"]
        Score["多模态非一致性分数 S_t = 3D预测-观测残差 + VLA动作方差 + 视觉偏离"]
        Mart["在线共形 / E-Value 鞅检验 (M_t <= 1/alpha ?)"]
        Attr["分层故障归因 (感知 / 轨迹 / 环境拓扑)"]
        Score --> Mart
        Mart -->|"越界 (M_t > 1/alpha): 刹车中断"| Attr
    end

    Pred -.->|"预期 3D 状态"| Score
    Mart -->|"正常 (M_t <= 1/alpha): 放行高频自主执行"| S1

    subgraph S1["System 1: 高频执行层 (10-50 Hz 快反应小脑)"]
        VLA["轻量 VLA 原子执行器 (SmolVLA / OpenVLA / π0.5 仅底层 VLM+Action Expert)"]
        Ctrl["物理机器人 / MuJoCo / LIBERO / RoboCasa"]
        VLA --> Ctrl
    end

    Ctrl -->|"实时 RGB-D 观测 + 本体状态 + 动作采样分布"| Score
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

### 4. Methodology（约 2.2 页）
- **4.1 Dynamic 3D Scene Graph & Skill Abstraction**（对应仓库 `scene_graph.py` + `skill_registry.py`）
- **4.2 Multimodal Nonconformity Scoring**（3D 预期-观测几何/语义残差 + VLA 动作块不确定性）
- **4.3 Distribution-Free Sequential Conformal Arbitrator**（标定流程、鞅检验统计量、理论安全界 Theorem 1 + 证明放附录）
- **4.4 Attribution-Guided Minimal-Intervention Recovery**（视觉视角调整 / 轨迹局部回退 / 3D 场景图失效重规划三层恢复策略）

### 5. Experiments（约 2.3 页）
- **5.1 Benchmarks & Implementation Details**
  - **主榜：`LIBERO`（Spatial / Object / Goal / Long）+ `LIBERO-Pro 2.0`**（重点评测静态干扰物 + 动态运行扰动）
  - **副榜：`RoboCasa`**（长程厨房移动操作：拿放、开柜/抽屉、动态重排）
  - **System 1 底座**：`SmolVLA` / `OpenVLA-OFT`（经 `pi05_agent_runtime` Client-Server 架构解耦调用）；**System 2 底座**：开源 Qwen-VL / 商用 VLM。
- **5.2 Main Results（Table 1 & Table 2）**
  - 对比：纯 VLA、纯 2D RUA、固定阈值双系统、无恢复 RUA+VLA、Ours（不同风险水平 $\alpha \in \{0.05, 0.10, 0.20\}$）。
- **5.3 Calibration & Risk-Latency Pareto Frontier（核心亮点图！）**
  - 画出随着 $\alpha$ 变化，**实测漏检率严格低于理论红线 $y=\alpha$** 的标定验证图，以及 **Success Rate vs. Avg Latency / VLM Calls** 的帕累托前沿曲线！
- **5.4 Ablation Studies（Table 3）**
  - 拆解：去掉 3D 残差 / 去掉 VLA 不确定性 / 换回固定阈值 / 去掉归因直接全量重来 / 去掉动态场景图失效。
- **5.5 Qualitative Case Studies**
  - 展示 `LIBERO-Pro 2.0` 运行时扰动中断与归因恢复、以及 `RoboCasa` 动态挪动物体后的场景图失效重规划连环图。

### 6. Limitations & Conclusion（约 0.5 页）
- 坦诚讨论极端高频接触力控失败（无触觉传感器时纯视觉监测的盲区）与未来向真机双臂拓展。

---

## 四、从当前仓库到论文实验的落地映射

| 论文核心模块 | 仓库对应位置 | 当前状态 | 下一步实操 |
| --- | --- | --- | --- |
| Dynamic 3D Scene Graph & SkillRegistry | `pi05_agent_application/scene_graph.py`, `skill_registry.py` | ✅ 基础骨架完成 | 补充 `ExpectedPostState` 3D 预测-观测残差计算 |
| Conformal Arbitrator（核心理论创新） | `pi05_agent_application/conformal_arbitrator.py` *(待建)* | ⬜ 待实现 | 实现非一致性分数、标定分位数与在线鞅/E-Value 检验 |
| System 1 VLA Client-Server Runtime | `pi05_agent_runtime/` | ✅ 通信协议与服务完成 | 在 3060 / 云端 GPU 上接通 `SmolVLA` / `OpenVLA` 真实推理 |
| LIBERO & LIBERO-Pro 2.0 适配器 | `src/pi05_agent_benchmarks/libero_adapter.py` *(待建)* | ⬜ 待实现 | 封装 LIBERO/LIBERO-Pro 观测与动作接口，跑通首个 Baseline |
| RoboCasa 适配器 | `src/pi05_agent_benchmarks/robocasa_adapter.py` *(待建)* | ⬜ 待实现 | 封装 RoboCasa 移动操作与铰接物体技能，跑长程泛化实验 |
| 自动批量评测与图表脚本 | `scripts/run_eval_benchmark.py` *(待建)* | ⬜ 待实现 | 自动输出 JSONL 轨迹、标定验证曲线与 LaTeX 表格 |

---

## 五、核心参考文献与开源资源链接

- **RUA 代表作**：
  - OpenRUA: [arXiv:2610.02459](https://arxiv.org/abs/2610.02459)
  - Democratizing Robot-Use Agents (`uni-robot-agent`): [arXiv:2611.01560](https://arxiv.org/abs/2611.01560)
- **VLA 与底层策略**：
  - SmolVLA: [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) · [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
  - $\pi_{0.5}$: [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) · $\pi_0$: [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)
  - OpenVLA: [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)
- **共形预测与不确定性量化**：
  - A Gentle Introduction to Conformal Prediction (Angelopoulos & Bates): [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
  - Evaluating Uncertainty and Quality of VLA-enabled Robots: [arXiv:2507.17049](https://arxiv.org/abs/2507.17049)
- **锁定实验基准**：
  - [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) · [LIBERO-X](https://arxiv.org/abs/2602.06556) · [RoboCasa](https://github.com/robocasa/robocasa)
- **关联内部文档**：[RUA 文献综述](./03_rua_literature_review.md) · [Benchmark 选型指南](./04_benchmarks_guide.md) · [共形与实验方法论](../study/05_conformal_uncertainty_and_paper_craft.md)
