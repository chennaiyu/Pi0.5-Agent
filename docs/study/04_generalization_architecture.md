# 04. 从「找东西拿起来」到通用多任务的泛化架构设计

你提出了一个非常关键的架构问题：**当前 Demo 聚焦在“找物体 + 拿起来”，后续怎样在不推翻重写的前提下，平滑泛化到整理桌面、拿放（Pick & Place）、开关抽屉、递送物品、多条件长程任务？**

好消息是：你现有的六边形架构 + `RobotToolRegistry` + `RUAAgentRunner` 已经具备极好的扩展底座。要从单一任务走向**通用具身任务泛化**，只需要做下面 **4 处清晰的抽象升级**。

---

## 一、现状局限 vs 泛化目标对照

| 维度 | 当前实现（偏“找 + 拿”） | 泛化升级后（通用长程具身任务） |
| --- | --- | --- |
| **目标表示** | `TargetSpec(label, color, location_hint)`（只描述一个物体） | **`GoalPredicate` / 目标状态集合**（如 `on(red_cup, living_room_table)`、`open(drawer_1)`） |
| **世界记忆** | 扁平表 `(zone, label, color) -> 3D pose` | **动态 3D 场景图（Dynamic 3D Scene Graph）**：节点（房间/家具/物体/机器人夹爪）+ 关系边（`on`、`inside`、`holding`、`open/closed`） |
| **操作接口** | `ManipulationPort.pick(obs)`（只有单一抓取方法） | **通用 `SkillRegistry`（原子技能插件库）**：`execute_skill(skill_name, args)` 统一接入 `pick`、`place`、`open`、`close`、`push`、`handover` |
| **完成校验** | 仅校验“看到了目标且置信度达标” | **通用 Verify-After-Act（后置条件 3D 验证）**：每个动作结束后校验对应的物理状态谓词是否成立 |

---

## 二、4 处核心架构改造方案（全部向下兼容）

### 改造 1：把 `ManipulationPort` 升级为可插拔「技能库 `SkillRegistry`」

不要为每个新动作（放、推、开抽屉、倒水）去改 `core` 里的固定方法签名，而是抽象统一的技能协议：

```python
class SkillPort(Protocol):
    @property
    def name(self) -> str: ...          # 如 "pick", "place", "open_drawer", "pour"
    @property
    def schema(self) -> Mapping[str, Any]: ...  # 参数 JSON Schema
    def precondition(self, world: SceneGraph, args: Mapping[str, Any]) -> tuple[bool, str]: ...
    def execute(self, args: Mapping[str, Any], timeout_s: float) -> SkillOutcome: ...
```

**威力在于**：
* **扩展新任务零侵入**：以后要支持“把厨房红杯子放到客厅桌上”，只需注册一个 `place` 技能；要支持“打开抽屉找钥匙”，只需注册 `open_articulated` 技能——核心的 `RUAAgentRunner` 一行代码都不用改！
* **底层策略自由切换**：同一个 `pick` 技能，今天在本地 CPU 可以接 IK/规则仿真，明天在 3060/Colab 上可以直接无缝换成 **`SmolVLA` / $\pi_{0.5}$ / `ACT`**！

### 改造 2：把 `InMemoryWorldModel` 升级为「动态 3D 场景图（Scene Graph）」

“找并抓”只需要知道物体在哪；但“把红杯子放到客厅桌子上”或“打开抽屉拿里面的苹果”需要知道**物体之间的拓扑关系和机器人自身持握状态**：

* **节点（Nodes）**：
  * `Region`（厨房、客厅、书房、卧室）
  * `Surface / Container`（桌子、抽屉、冰箱，带属性 `state = open | closed`）
  * `Object`（杯子、苹果、书，带 3D 位姿、置信度、时间戳）
  * `Robot`（当前所在区域、`holding_object_id = None | obs_id`）
* **有向边（Edges）**：
  * `(red_cup, ON, kitchen_table)`
  * `(green_apple, INSIDE, study_drawer)`
  * `(robot, HOLDING, red_cup)`
* **给 RUA 带来的能力飞跃**：
  * 如果用户说“把厨房红杯子拿到客厅桌上”，RUA 查场景图发现自己 `holding=None`，就知道先 `pick(red_cup)` → `nav_goto(living_room)` → `place(red_cup, living_room_table)`；
  * 如果用户说“拿苹果”，而场景图记录 `holding=red_cup`（手占着），RUA 能自动推理出“必须先放下手里的红杯子，再去拿苹果”！

### 改造 3：引入通用「前置/后置条件验证（Precondition & Verify-After-Act）」

不同任务虽然动作五花八门，但**可靠性闭环是完全通用的**：

1. **Precondition Gate（执行前检查）**：
   - `pick(obj)` 前检查：`holding is None`、目标已 3D 验证且在可达范围内、`allow_manipulation=True`；
   - `place(obj, surface)` 前检查：`holding == obj`、目标表面在视野内且有空闲放置点。
2. **Postcondition Verification（执行后 3D 校验）**：
   - `pick` 后检查：夹爪非空闭合 + 桌面原位置物体消失；
   - `place` 后检查：目标 3D 坐标落在目标表面上方且已松爪；
   - `open_drawer` 后检查：抽屉面板 3D 位移超过阈值。
   - **校验不通过 → 自动触发 Failure Recovery（不静默假成功）！**

### 改造 4：把规划器从“规则拆解”升级为“LLM/VLM 通用规划 + 领域无关 ReAct”

* 现在的 `DeterministicRUAPolicy` 适合做离线单测和无 Key 兜底；
* 当接入通用大模型（`OpenAICompatibleRUAPolicy` + Qwen / DeepSeek / GPT / Claude）后，只要把 **`SkillRegistry` 的所有工具 Schema + 当前 3D 场景图摘要** 放进上下文，大模型**天然就能组合任意未见过的新任务**，例如：
  - **跨房间搬运**：*“把厨房的红杯子拿到书房桌子上，顺便把客厅的蓝水瓶放到卧室”*
  - **条件分支任务**：*“去厨房看看红杯子还在不在，如果在就拿过来；不在就去客厅找蓝水瓶”*
  - **空间整理任务**：*“把所有红色的东西都收集到厨房桌子上”*

---

## 三、推荐演进节奏（避免一口吃成胖子）

不要一次性把 4 个改造全铺开，按下面 3 小步稳扎稳打，每一步都能直接写进论文的“方法与泛化实验”章节：

1. **第一步（立刻可做）**：在现有 MuJoCo 公寓里新增 `place` 技能 + `holding` 状态（把 `ManipulationPort` 升级成 `SkillRegistry`），跑通 **Pick & Place（跨房间拿放）** 和 **多条件整理任务**，验证“一套 RUA Harness 零修改支持多类任务”。
2. **第二步（接入公开基准）**：把 `SkillRegistry` + `Verify-After-Act` + `Dynamic Scene Graph` 接到 **LIBERO-Long** 或 **RoboCasa**，天然覆盖开抽屉、开关门、拿放、堆叠等 10+ 种异构任务，直接证明架构的跨任务泛化性。
3. **第三步（接轻量 VLA）**：把 `SkillRegistry` 里的底层抓取/放置/开抽屉技能从规则/IK 换成开源 **`SmolVLA` / $\pi_{0.5}$**，并在执行层挂载失败监控器，完成整篇论文的终极闭环！
