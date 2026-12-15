# 02. RUA 与具身机器人核心先验知识

## 1. 为什么会出现 RUA（Robot-Use Agent）？

具身智能目前有三条主路线：

1. **传统机器人模块化栈（SLAM + Nav2 + MoveIt2 + 规则状态机）**
   - 优点：精准、稳定、可验证、安全可控。
   - 缺点：写死规则，换个新指令或没见过的物体就不会做。
2. **端到端 VLA（Vision-Language-Action，如 OpenVLA / $\pi_0$ / $\pi_{0.5}$）**
   - 优点：直接从图像+文字输出高频连续机械臂动作（10~50Hz），擅长精细柔顺操作。
   - 缺点：极度吃数据和算力；遇到长程多步逻辑、跨房间探索或分布外干扰物容易崩溃。
3. **RUA（Robot-Use Agent，2026 年秋季兴起）**
   - 核心思想：类比大模型操作电脑的 **Computer-Use Agent**，把机器人底层的感知、导航、测量和操作封装成一套标准 **Robot Harness（Agent-Robot Interface, ARI）**，让通用 LLM/VLM 通过工具调用来操作物理机器人。
   - 优点：零样本泛化与高层推理极强，不需要海量真机轨迹从头训练；容易做安全门控、记忆管理与可解释排错。
   - 缺点：纯 RUA 延迟偏高、2D VLM 缺乏 3D 空间精度、不擅长毫秒级高频精细控制。

---

## 2. 具身机器人最关键的 4 个底层物理概念

软件 AI Agent 转具身 RUA，最容易踩的坑都在“物理与几何”里：

### (1) 坐标系与变换（Coordinate Frames / TF）
机器人世界里每个坐标都必须带 `frame_id`（绝不能只写一个裸 `(x, y, z)`）：
* **`map`（世界地图系）**：固定在房间地面上，所有房间路点、空间记忆里的物体坐标都统一存到 `map` 系。
* **`base_link`（机器人底盘系）**：固定在机器人中心，随机器人移动旋转。
* **`head_cam`（相机光学系）**：固定在摄像头上。注意 **MuJoCo / OpenGL 相机系**是 `+X 向右, +Y 向上, -Z 向前`；而 **ROS / OpenCV 相机系**通常是 `+X 向右, +Y 向下, +Z 向前`，做反投影时绝不能混用！

### (2) RGB-D 针孔相机 3D 反投影（2D 像素 → 3D 世界坐标）
VLM 或 YOLO 只能告诉你物体在图像里的 2D 框 `(u, v)`，机器人要抓它必须知道它在 3D 世界里的 `(X, Y, Z)`：
1. 已知相机内参焦距 $f_x, f_y$、光心 $c_x, c_y$，以及深度图上该像素的深度 $d$（米）；
2. 先算相机坐标系下的 3D 点（MuJoCo 约定）：
   $$x_{\text{cam}} = \frac{(u - c_x) \cdot d}{f_x}, \quad y_{\text{cam}} = -\frac{(v - c_y) \cdot d}{f_y}, \quad z_{\text{cam}} = -d$$
3. 再用相机外参（位置 $t$ 和旋转矩阵 $R$）变换到 `map` 世界系：
   $$p_{\text{world}} = t + R \cdot p_{\text{cam}}$$
*(本项目 `src/pi05_agent_perception/pi05_agent_perception/color_vision.py` 里的 `backproject_mujoco_pixels` 就是标准实现。)*

### (3) 为什么必须做“多帧时空一致性验证”？
真实相机存在运动模糊、反光、遮挡、时间戳延迟，视觉模型也经常单帧抽风误报：
* **时间新鲜度检查**：过期超过阈值（如 > 5s）的图像绝对不能用来指导当前抓取。
* **多帧空间一致**：连续 $N$ 帧（如 2 帧）都检测到同一目标，且反投影后的 3D 世界坐标漂移 $\le 0.25\text{m}$，才算 `VERIFIED`（本项目 `TemporalConsistencyVerifier`）。

### (4) 不可逆物理动作与安全边界
软件里调错 API 可以撤回；机器人撞墙、把杯子扫下桌子是不可逆的。因此 RUA 必须把**只读感知工具**（`memory_query`、`vision_scan`）和**改变物理状态的工具**（`nav_goto`、`manip_pick`）严格区分，并在执行层加显式安全策略门控。

---

## 3. 写论文必知的主流仿真 Benchmark（选型参考）

| Benchmark | 底层物理引擎 | 核心任务类型 | 特点与适合方向 |
| --- | --- | --- | --- |
| **LIBERO / LIBERO-PRO** | MuJoCo / robosuite | 桌面长程操作（Spatial / Object / Goal / Long） | **最推荐首选**：轻量、开源 VLA/RUA 权重最全（SmolVLA、OpenVLA、Fast-RUA 都刷它），极易做公平对比 |
| **RoboCasa** | MuJoCo / robosuite | 家庭厨房移动操作（开门、开抽屉、拿放物品） | 场景丰富逼真，非常适合“空间记忆 + 移动操作”长程任务 |
| **ManiSkill3** | SAPIEN / PhysX | GPU 并行精细操作与铰接物体交互 | 仿真吞吐极快，适合强化学习与大规模评估 |
| **Habitat (HM3D / GOAT)** | Bullet / Magnum | 真实扫描 3D 室内大场景视觉导航与多目标寻物 | 纯导航/寻物/动态记忆方向顶会标配 |
| **SIMPLEREnv** | ManiSkill / SAPIEN | 高 Sim2Real 相关性的通用策略评测 | 专门用于验证仿真分数与真机表现的一致性 |
