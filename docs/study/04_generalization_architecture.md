# 04. 3D 场景图与通用任务泛化架构设计（深度版）

---

## 1. 为什么“找东西 + 拿起来”只是通用具身任务的一个子集？

现实家庭/工业里的开放长程任务千变万化：
- 跨房间搬运：*“把厨房红杯子拿到书房桌上”*（Pick & Place）
- 铰接物体交互：*“打开上层抽屉，把绿苹果放进去再关上”*（Open → Place → Close）
- 空间整理与条件分支：*“如果桌上杯子是空的就收进水槽，否则递给客厅里的人”*

如果每加一种任务就写一个新的 `UseCase` 类和一堆 `if-else`，系统很快会失控且完全无法泛化到 `RoboCasa` / `LIBERO-Long`。**真正能泛化的架构必须具备 3 个通用抽象**：**动态 3D 场景图（状态表征）+ 插件式技能库（动作空间）+ 预测编码 3D 残差（通用校验）**。

---

## 2. 核心抽象一：动态 3D 场景图（Dynamic 3D Scene Graph, DSG）

### 学术脉络（写 Related Work 必知）
- **3D Dynamic Scene Graphs**（Rosinol et al., RSS/IJRR）：将 3D 环境分层为“建筑 → 房间 → 家具/容器 → 物体 → 代理（机器人）”图结构；
- **ConceptGraphs**（ICRA 2024）& **SayPlan**（CoRL 2023）：将开放词汇 VLM 特征绑定到 3D 场景图节点上，让 LLM 通过检索局部子图实现大规模建筑中的长程规划。

### 场景图的核心要素（本项目已落原型：`src/pi05_agent_application/pi05_agent_application/scene_graph.py`）
定义场景图 $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$：
- **节点 $\mathcal{V}_t$**：
  - 区域节点 `Region`（厨房、客厅、书房、卧室）
  - 表面/容器节点 `Surface / Container`（带状态属性 `open | closed`、`free_spots`）
  - 物体节点 `Object`（语义标签、颜色/属性、3D 世界坐标 `map`、观测时间戳、衰减置信度 $c(t)$）
  - 机器人本体节点 `Robot`（当前所在区域、`holding_object_id`）
- **有向关系边 $\mathcal{E}_t$**：
  - `ON(cup, kitchen_table)`、`INSIDE(apple, top_drawer)`、`HOLDING(robot, cup)`、`NEAR(robot, kitchen_table)`

**它如何赋予 Agent 通用推理能力？**
当用户下达“把红杯子放到书房”时，哪怕你没写过任何专属逻辑，大模型读到 `scene_summary()` 里的 `holding=None, ON(cup, kitchen_table)`，就会自动推导出：
`nav_goto(kitchen) → vision_scan(cup) → pick(cup) → nav_goto(study) → place(cup, study_desk)`；
如果此时机器人手里已经拿着苹果（`HOLDING(robot, apple)`），前置条件检查会拦截 `pick(cup)` 并提示 `already holding apple`，RUA 就能自主决定先把苹果放到当前桌上再拿杯子！

---

## 3. 核心抽象二：统一插件式技能库（`SkillRegistry` + 符号前后置条件）

借鉴经典人工智能规划（PDDL / STRIPS）的思想，把每个机器人能力封装成标准 `SkillPort`（本项目实现：`skill_registry.py`）：

| 技能名 | 符号前置条件（Precondition） | 底层实现（可热切换） | 预期物理后置效果（Expected Effect） |
| --- | --- | --- | --- |
| `pick(obs_id)` | `holding == None` 且目标已 3D 验证且可达 | IK / ACT / `SmolVLA` / $\pi_{0.5}$ | 删除 `ON(obj, zone)`，新增 `HOLDING(robot, obj)` |
| `place(target_zone)` | `holding == obj` 且机器人位于 `target_zone` | IK / `SmolVLA` | 删除 `HOLDING(robot, obj)`，新增 `ON(obj, target_zone)` |
| `open(container_id)` | `state(container) == closed` 且手空 | 铰接操作 VLA / 柔顺控制 | 更新 `state(container) = open`、面板 3D 位移 $> \delta$ |
| `close(container_id)` | `state(container) == open` | 铰接操作 VLA / 推力控制 | 更新 `state(container) = closed` |

**工程与学术双重优势**：
- 扩展到 `RoboCasa` 的 10+ 种厨房操作时，**RUA 核心循环一行代码不用改**，只需往 `SkillRegistry` 注册新技能；
- 底层技能可以通过 `pi05_agent_runtime`（Client-Server 架构）无缝指向远端 3060 / 云端 GPU 上的轻量 VLA。

---

## 4. 核心抽象三：从“手写规则校验”升级到「Predictive-Coding 3D 残差」

**新手常踩的坑**：为 `cup` 写死“高度在 0.10~0.24m”，为 `place` 写死“z 坐标在 0.75~0.85m”——这种规则一换新数据集（如 `RoboCasa` 里各种各样的碗、锅、微波炉门）就会碎一地。

**顶会级泛化解法（预测编码残差校验）**：
1. **执行前先做 3D 预期预测**：调用技能 $u$ 前，根据技能语义变换预测执行后 3D 场景图应满足的预期几何-语义状态 $\hat{\mathcal{G}}_{t+1}$（例如 `pick` 预期桌面目标点云消失且夹爪宽度处于 $(w_{\min}, w_{\max})$；`place` 预期目标区域新增与持握物体特征一致的 3D 聚类；`open` 预期容器前表面沿法向位移显著）；
2. **执行后算统一 3D 残差**：将真实 RGB-D 重建的观测 $\mathcal{G}_{t+1}$ 与预期 $\hat{\mathcal{G}}_{t+1}$ 计算距离残差 $s_{\text{3D}}(t+1) = D(\mathcal{G}_{t+1}, \hat{\mathcal{G}}_{t+1})$；
3. **残差直接喂给共形仲裁器（见第 05 篇）**：不需要为每个物体手写形状硬阈值，而是用少量正常轨迹标定出统计分布阈值 $\hat{q}_\alpha$，实现**跨物体、跨技能的零样本通用自检**！

---

## 参考链接

- **3D 场景图代表工作**：SayPlan / ConceptGraphs / 3D Dynamic Scene Graphs（检索关键词：`SayPlan CoRL 2023`、`ConceptGraphs ICRA 2024`）
- **本仓库对应实现**：`src/pi05_agent_application/pi05_agent_application/scene_graph.py`、`skill_registry.py`
- **下一篇**：[05. 不确定性量化、共形风险控制与顶会实验方法论](./05_conformal_uncertainty_and_paper_craft.md)
