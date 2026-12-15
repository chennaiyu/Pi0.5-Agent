# 包结构与重构状态（最新）

当前工程按边界清晰的 ROS 2 多包架构拆分（共 **8 个包**），核心业务与中间件/仿真器完全解耦：

- `pi05_agent_core`：纯 Python 领域模型（含 RUA 工具协议、3D 场景图边、技能结果）和 10 个核心 Ports，零 ROS/仿真依赖。
- `pi05_agent_application`：
  - RUA Harness 拆分为单职责模块：`rua_tools.py`、`rua_policies.py`、`rua_runner.py`（`rua_harness.py` 保留兼容导出）；
  - 状态与技能层：`world_memory.py`、`scene_graph.py`（动态 3D 场景图）、`skill_registry.py`；
  - 用例与编排：`search_object.py`、`use_cases.py`、`orchestrator.py`、`_telemetry.py`。
- `pi05_agent_msgs`：ROS 2 Action、Message、Service 契约定义（`FindObject.action`、`GetCapabilities.srv`、`CancelTask.srv` 等）。
- `pi05_agent_perception`：RGB-D 3D 点云反投影与几何校验（`color_vision.py`）、多帧时空一致性验证（`temporal_verifier.py`）、开放词汇 VLM / YOLO-World 适配器（`open_vocab_detectors.py`）、双语解析与意图分类（`goal_parser.py`）、共享 HTTP 客户端（`_openai_http.py`）。
- `pi05_agent_navigation`：路点规划去重（`waypoint_planner.py`）与 `Nav2NavigationAdapter` 占位。
- `pi05_agent_runtime`：算力与大脑分离的 Client-Server HTTP/JSON 推理服务（`protocol.py`、`server.py`、`client.py`），支持本地 `StubVLAPolicyBackend` 与远端 GPU `LeRobotVLAPolicyBackend`。
- `pi05_agent_sim`：MuJoCo 4 房间物理场景与录制（`mujoco_world.py`）、导航/视觉适配器（`mujoco_adapters.py`）、拿放技能插件（`mujoco_skills.py`）、统一会话装配工厂（`session.py`）以及标准 URDF 加载器（`urdf_loader.py` + `sample_arm.urdf`）。
- `pi05_agent_bringup`：预留 ROS 2 启动与配置包。

### 当前质量状态
- `ruff check src tests scripts`：0 警告
- `mypy --strict`：39 个源文件 0 错误
- `pytest`：29 / 29 全部通过（涵盖单测、抗干扰闭环、动态记忆失效、跨房间拿放、Client-Server HTTP 回环、URDF 加载渲染）

### 尚未完成的两大板块
1. **科研算法与公开基准层**：`conformal_arbitrator.py`（在线共形风险控制双系统仲裁器）与 `LIBERO / LIBERO-Pro 2.0`、`RoboCasa` 公开基准适配器（详见 [05_paper_proposal_draft.md](../research/05_paper_proposal_draft.md)）。
2. **ROS 2 实机运行层**：`pi05_agent_ros`（`FindObject` Action Server、真实 Nav2 Action Client、相机/TF2 订阅与 Launch 文件）。
