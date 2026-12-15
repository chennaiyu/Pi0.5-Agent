# 02. RUA、3D 几何、URDF 与 ROS 2 核心先验（深度版）

软件 AI Agent 迁移到物理机器人（RUA）时，80% 的真实 Bug 和论文核心难点都来自**三维几何、传感器噪声、物理不可逆性与机器人中间件**。本文把这 5 块底层硬核知识一次讲透。

---

## 1. 坐标系与 $SE(3)$ 刚体变换（TF 基础）

机器人世界里，**任何没有标注 `frame_id` 的坐标都是危险的垃圾数据**。

### 常见 4 大坐标系
1. **`map`（全局地图系）**：固定在地面（如房间原点），右手系，通常 `+Z 朝上`。空间记忆与导航路点都存在 `map` 系。
2. **`base_link`（底盘本体晶）**：固定在机器人底座中心，通常 `+X 朝前，+Y 朝左，+Z 朝上`（ROS REP-103 标准）。
3. **`ee_link`（机械臂末端执行器系）**：固定在夹爪中心，用于描述抓取位姿。
4. **`head_cam` / `wrist_cam`（相机光学系）**：**最容易踩大坑的地方！**
   - **OpenGL / MuJoCo 相机约定**：`+X 向右，+Y 向上，-Z 朝相机正前方`（视线方向是 `-Z`）。
   - **OpenCV / ROS `camera_optical_frame` 约定**：`+X 向右，+Y 向下，+Z 朝相机正前方`（视线方向是 `+Z`）。
   - 两者绕 X 轴差了 $180^\circ$ 旋转！做 3D 反投影时如果搞混，算出来的物体全在机器人脑后或地下。

### 齐次变换矩阵 $T \in SE(3)$
一个坐标系 $B$ 相对于坐标系 $A$ 的位姿由旋转矩阵 $R_{AB} \in SO(3)$（$3\times 3$ 正交矩阵）和平移向量 $t_{AB} \in \mathbb{R}^3$ 组成：

$$T_{AB} = \begin{bmatrix} R_{AB} & t_{AB} \\ 0 & 1 \end{bmatrix}, \quad p_A = R_{AB}\, p_B + t_{AB}$$

多级坐标链可直接连乘：$T_{\text{map}\leftarrow\text{cam}} = T_{\text{map}\leftarrow\text{base}} \cdot T_{\text{base}\leftarrow\text{head}} \cdot T_{\text{head}\leftarrow\text{cam}}$。在 ROS 2 里由 **TF2** 实时维护这棵带时间戳的变换树；在 MuJoCo 里直接由前向运动学算出 `data.cam_xpos`（即 $t$）和 `data.cam_xmat`（即 $R$）。

---

## 2. RGB-D 针孔相机模型与 3D 点云反投影推导

### 内参矩阵 $K$（从视场角 `fovy` 推焦距）
给定图像分辨率 $W \times H$ 与垂直视场角 $\theta_y$（`fovy`）：

$$f_y = \frac{H / 2}{\tan(\theta_y / 2)}, \quad f_x = f_y \text{（方形像素）}, \quad c_x = \frac{W - 1}{2}, \quad c_y = \frac{H - 1}{2}$$

### 像素 $(u, v)$ + 深度 $d$ → 3D 世界点（MuJoCo 约定）
假设检测器（RGB-D / YOLO-World / VLM）给出目标像素 $(u, v)$，深度图在该点测得沿光轴方向的真实距离 $d$（米）：

1. 像素坐标反投影到相机系（注意图像 $v$ 轴向下，而 MuJoCo 相机 $+Y$ 向上，故带负号；视线为 $-Z$，故 $z_{\text{cam}} = -d$）：
   $$p_{\text{cam}} = \begin{bmatrix} (u - c_x) \cdot d / f_x \\ -(v - c_y) \cdot d / f_y \\ -d \end{bmatrix}$$
2. 经外参变换到 `map` 世界系：
   $$p_{\text{map}} = t_{\text{cam}} + R_{\text{cam}} \, p_{\text{cam}}$$

### 真机深度图的 3 个现实陷阱（Sim2Real 必知）
1. **边缘飞点与背景泄漏**：如果直接取 2D 检测框内所有像素的深度平均，框角落里的墙面/桌面深度会把 3D 中心拉偏几十厘米！**工程标准做法**：只取框内中心 60% 区域（或分割掩码）的**中位数（Median）**而非均值，并过滤 `NaN`、`0` 和超量程值（见本项目 `backproject_bbox_center`）。
2. **反光/透明物体空洞**：真实 RealSense D435i 遇到透明玻璃杯或强反光不锈钢时，深度图会出现大块 `0` 值空洞。
3. **时间戳异步（Stale Image）**：相机图像比机器人运动慢 100ms 时，如果拿旧图配机器人当前位置反投影，高速转弯时定位误差会高达十几厘米——因此必须严格校验 `image.timestamp` 与 TF 时间对齐。

---

## 3. URDF vs MJCF（MuJoCo XML）深度对比

做机器人仿真绕不开这两种描述文件：

| 特性 | **URDF**（Unified Robot Description Format） | **MJCF**（MuJoCo XML） |
| --- | --- | --- |
| **定位** | ROS / ROS 2 生态标准机器人描述格式 | MuJoCo 原生高精度物理仿真格式 |
| **树结构** | 严格树形（`link` + `joint`），不支持闭链运动学 | 支持嵌套 `body`、柔体、肌腱、闭链约束（`equality`） |
| **执行器与传感器** | **默认不含物理执行器参数与 MuJoCo 相机** | 原生定义 `<actuator>`（位置/速度/力矩 PID）、`<camera>`、`<sensor>` |
| **常见导入坑** | 含 ROS 伪路径 `package://pkg/meshes/a.dae`；惯性矩阵可能不满足物理三角不等式 | 需要 `<mujoco><compiler meshdir="..." balanceinertia="true"/></mujoco>` 且偏好 `.stl`/`.obj` |

> 本项目 `src/pi05_agent_sim/pi05_agent_sim/urdf_loader.py` 通过 `preprocess_urdf_xml()` + `mujoco.MjSpec` 自动完成 `package://` 路径替换、惯量平衡、`position` 执行器按关节名绑定和末端相机挂载。

---

## 4. ROS 2 核心架构速通（为什么本项目核心与 ROS 解耦？）

ROS 2 是工业界事实上的机器人通信操作系统，底层基于 **DDS**（去中心化发布/订阅中间件），核心只有 4 种通信原语：

1. **Topic（话题，异步数据流）**：高频持续数据，如相机图像 `/camera/color/image_raw`、激光雷达 `/scan`、状态事件 `/pi05_agent/events`。
2. **Service（服务，同步短请求-响应）**：瞬时查询或开关，如 `/pi05_agent/get_capabilities`、`/pi05_agent/cancel_task`。
3. **Action（动作，长时可取消带进度的任务）**：由 `Goal` + 持续 `Feedback`（进度百分比）+ 最终 `Result` 组成，如 `/navigate_to_pose`（Nav2 导航）和本项目的 `FindObject.action`。
4. **Parameters & QoS**：参数严禁硬编码；QoS 决定丢包策略（如传感器用 `BestEffort`，关键事件用 `Reliable + TransientLocal`）。

**为什么一定要把 `core` 和 `application` 与 `rclpy` 彻底解耦（六边形架构）？**
- 方便在 Windows / Mac / Google Colab 等无 ROS 2 环境中毫秒级跑 100% 单元测试与大规模 Benchmark 评测；
- 更换仿真器（MuJoCo ↔ LIBERO ↔ RoboCasa ↔ Gazebo）或更换硬件厂商驱动时，RUA 大脑与论文核心算法**一行不用改**！

---

## 5. RUA 论文常用评测基准与官方资料

详细选型见 [04_benchmarks_guide.md](../research/04_benchmarks_guide.md)，核心记住“1 主 1 辅”：
- **主榜**：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) + [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)（MuJoCo 底层，强静/动态运行时扰动，直接命中可验证鲁棒性与失败恢复）；
- **副榜**：[RoboCasa](https://github.com/robocasa/robocasa)（MuJoCo 底层，大规模厨房长程移动操作，专门证明动态 3D 场景图与 `SkillRegistry` 跨任务泛化）。

### 官方技术文档参考
- [MuJoCo 官方文档（MJCF / MjSpec / 相机约定）](https://mujoco.readthedocs.io/)
- [ROS 2 官方文档（Topic / Service / Action / TF2）](https://docs.ros.org/)
- [Hugging Face LeRobot 开源具身框架](https://github.com/huggingface/lerobot)
- **下一篇**：[03. 模仿学习、VLA 原理与双系统架构](./03_vla_and_dual_system.md)
