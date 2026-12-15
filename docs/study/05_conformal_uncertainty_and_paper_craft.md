# 05. 不确定性量化、共形风险控制与顶会实验方法论

> 本篇专门拆解 **如何把一个“好用的机器人系统”升级成“有严格数学保证、能打动 CoRL / RSS / CVPR / IEEE T-RO 审稿人的顶级论文”**。

---

## 1. 不确定性量化（Uncertainty Quantification, UQ）：机器人怎么知道“我可能要失败了”？

不确定性分两类，在具身智能中对应完全不同的恢复动作：
1. **偶然不确定性（Aleatoric Uncertainty）**：环境本身的物理随机性或传感器噪声（如强反光、遮挡、深度图空洞）。**解决办法**：换视角主动观测（Active Perception）或多帧融合。
2. **认知不确定性（Epistemic Uncertainty）**：模型没见过当前分布（OOD，如 `LIBERO-Pro 2.0` 的新光照、新干扰物、未见位置）。**解决办法**：不能继续盲信 System 1 VLA，必须中断并交给具备强泛化常识的 System 2（RUA）接管！

### 如何在不重训 VLA 的前提下，低成本提取执行不确定性？
在 System 1（如 `SmolVLA` / Diffusion / Flow Matching VLA）推理时，有以下 3 种几乎零额外训练成本的强信号：
1. **Flow/Diffusion 多次采样离散度（Action Chunk Variance）**：对同一观测以极小 batch（如 $M=4$ 个不同初始高斯噪声）并行采样 $M$ 条动作块 $\{A^{(1)}, \dots, A^{(M)}\}$，计算方差：
   $$s_{\text{act}}(t) = \frac{1}{M} \sum_{m=1}^{M} \| A^{(m)} - \bar{A} \|_2^2$$
   当模型在分布内很笃定时，多条采样轨迹高度一致（方差极小）；一旦进入 OOD 扰动或视觉歧义区，采样轨迹剧烈分叉（方差飙升）！
2. **预测-实际执行残差（Closed-Loop Tracking / 3D Residual）**：比较上一帧预测的预期 3D 状态与当前真实 RGB-D 观测的偏离度 $s_{\text{3D}}(t)$（能敏锐捕捉滑落、空抓、物体被挪动）。
3. **视觉特征流形偏离度（Embedding Mahalanobis / Cosine Distance）**：把 VLM 视觉编码器输出的当前帧特征 $z_t$ 与标定集正常特征中心算余弦距离，立刻捕获相机掉帧、强遮挡、剧烈光照变化。

---

## 2. 15 分钟彻底搞懂「共形预测（Conformal Prediction）」与统计安全界

### 为什么审稿人极爱共形预测？
传统工程做法是拍脑袋设阈值：“方差 > 0.05 就报错”。审稿人必问：**“0.05 怎么来的？换个任务还成立吗？有没有理论保证？”**

**共形预测（Split Conformal Prediction）** 的魔力在于：**不需要假设数据服从高斯分布，也不需要重训神经网络**，只要有一小批标定数据（Calibration Set），就能给出严格的 **Distribution-Free Finite-Sample Guarantee（分布无关的有限样本数学保证）**！

### 4 步手算懂 Split Conformal Prediction（带具体例子）
假设我们设计了一个非一致性分数（Nonconformity Score）$S(x) \in \mathbb{R}_{\ge 0}$（分数越大代表越可疑/越可能失败）：

1. **收集标定集**：在正常（成功）轨迹上跑 $n$ 个样本（比如 $n = 100$ 个正常执行片段），算出它们的非一致性分数 $S_1, S_2, \dots, S_n$。
2. **设定容忍风险水平 $\alpha$**（例如 $\alpha = 0.05$，代表最多允许 5% 误报/漏检）。
3. **计算共形分位数阈值 $\hat{q}_\alpha$**：
   $$\hat{q}_\alpha = \text{Quantile}\left(\{S_1, \dots, S_n\},\; \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}\right)$$
   - *数值例子*：$n=100, \alpha=0.05$，则取第 $\lceil 101 \times 0.95 \rceil = 96$ 大的分数作为阈值 $\hat{q}_{0.05}$！
4. **在线判定与核心定理**：在测试时遇到新状态 $x_{\text{test}}$，只要观测与标定分布可交换（Exchangeable），数学上严格保证：
   $$\mathbb{P}\big(S(x_{\text{test}}) \le \hat{q}_\alpha\big) \ge 1 - \alpha$$
   反过来，一旦 $S(x_{\text{test}}) > \hat{q}_\alpha$，就在统计意义上以高置信度拒绝“当前处于正常执行分布”的原假设，**立刻触发双系统中断**！

### 进阶：面向连续时间序列的在线鞅 / E-Value 检验（解决机器人多步相关性）
机械臂执行是**时间序列**（相邻帧高度相关，不完全独立同分布），直接逐帧做单点检验容易误触发。学术界最优雅的升级是 **Testing-by-Betting / E-Value Martingale（在线鞅变点检测）**：
- 每一步把非一致性分数映射成似然比代理 $e_t \ge 0$（正常分布下 $\mathbb{E}[e_t] \le 1$）；
- 维护累积财富鞅 $M_t = M_{t-1} \cdot e_t$（初始 $M_0 = 1$）；
- 根据 **Ville 不等式（Ville's Inequality）**，在任意停时（任意长的机械臂轨迹上！），正常执行时财富超过 $1/\alpha$ 的概率严格受控：
  $$\mathbb{P}\left(\exists\, t \ge 1 : M_t \ge \frac{1}{\alpha}\right) \le \alpha$$
- **直觉极美**：单帧偶然抖动不会立刻误报警，但只要连续 2~3 帧持续偏离正常流形，$M_t$ 会呈指数级冲破 $1/\alpha$，**既快（亚秒级响应）又稳（几乎零误中断），还自带任意长程轨迹的严格数学定理！**

---

## 3. 分层归因恢复（Attribution-Guided Recovery）：报警之后干什么？

报警只是前半场，**精准修复**才是拉高 `LIBERO-Pro 2.0` 和 `RoboCasa` 成功率的后半场。把总分数拆成可解释分量 $S_t = w_1 s_{\text{vis}} + w_2 s_{\text{act}} + w_3 s_{\text{3D}}$ 后，哪个分量主导越界就触发对应的最小代价动作：

| 主导越界分量 | 物理含义（发生了什么） | 最小代价恢复动作（Minimal Intervention） |
| --- | --- | --- |
| $s_{\text{vis}}$ 主导 | 光照剧变、相机遮挡/掉帧 | 不重置任务！先触发**主动视角微调**或唤醒慢速 VLM 重定位 |
| $s_{\text{act}}$ 主导 | 机械臂卡死、末端抖动、OOD 轨迹分叉 | **局部回退（Backtrack）$k$ 步**到最近低风险安全位姿，微调子目标后重启 VLA |
| $s_{\text{3D}}$ 主导 | 物体滑落、空抓、或物体根本已被挪走 | 更新/作废 **3D 场景图** 关系边，唤醒 **System 2 RUA** 重新规划探索或抓取 |

---

## 4. 顶会论文实验设计与审稿人防线清单

### 必做的 4 组关键实验
1. **主性能表（Main Comparison）**：在 `LIBERO` + `LIBERO-Pro 2.0` 和 `RoboCasa` 上对比：纯 VLA（`SmolVLA` / `OpenVLA`）、纯 RUA（开源 VLM）、启发式固定阈值双系统、无恢复 RUA+VLA、**你的完整方法**。
2. **理论标定验证图（Calibration Plot）**：横轴预设风险 $\alpha \in [0.02, 0.30]$，纵轴实测误报/漏检率，验证实测曲线始终紧贴并位于理论安全界 $y = \alpha$ 下方。
3. **效率-精度帕累托前沿图（Pareto Frontier）**：横轴平均延迟/VLM 调用次数，纵轴扰动任务成功率，证明你的方法位于左上角最优前沿（比纯 VLA 稳得多，比纯 RUA 快得多）。
4. **完整消融表（Ablation Study）**：逐项移除共形鞅检验（换回固定阈值）、移除 3D 残差、移除 VLA 不确定性、移除归因恢复（换回盲目全量重试）、移除动态场景图失效，确保**每一项创新都有真实可复现的掉点证据**。

### 提前堵死 Reviewer 2 的 3 个经典攻击点
1. **“标定集是不是泄露了测试扰动？”** → 明确声明：标定集**只采自无扰动的标准成功轨迹**，测试时面对的是**完全未见过的 `LIBERO-Pro 2.0` 42 种静/动态扰动**！
2. **“是不是只在某一个 VLA 上有效？”** → 至少在 **2 个不同底座**（如 `SmolVLA` + `OpenVLA` 或 $\pi_{0.5}$）上跑通同一套免重训插件，证明模型无关（Model-Agnostic）。
3. **“计算开销大不大？”** → 专门列出模块耗时分解表（非一致性分数 + 鞅更新耗时 $< 2\text{ ms}$，相比 20Hz 控制周期 50ms 几乎为零开销）。

---

## 核心理论与评测参考链接

- **共形预测必读经典教程**：[A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification (Angelopoulos & Bates, arXiv:2107.07511)](https://arxiv.org/abs/2107.07511)
- **VLA 不确定性评估**：[Evaluating Uncertainty and Quality of Vision-Language-Action-enabled Robots (arXiv:2507.17049)](https://arxiv.org/abs/2507.17049)
- **扰动鲁棒性基准**：[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) · [LIBERO-X (arXiv:2602.06556)](https://arxiv.org/abs/2602.06556) · [RoboCasa](https://github.com/robocasa/robocasa)
- **返回学习地图**：[00_study_index.md](./00_study_index.md) · **论文提案**：[05_paper_proposal_draft.md](../research/05_paper_proposal_draft.md)
