# 工业化开发规范

- Python 3.10/3.12 按 ROS 发行版固定；`ruff`, `mypy`, `pytest` 作为 CI 门槛。
- 所有公共接口写类型标注、docstring 和错误码；禁止裸 `except`。
- 参数只来自 ROS parameters/config，禁止在节点中硬编码机器人地址、frame 或模型路径。
- 日志使用 task_id 和 reason_code；禁止输出敏感图像/凭据。
- 每个功能先写验收场景和故障场景；每次模型升级记录 checkpoint、配置、数据版本。
- Git 分支保护、代码评审、语义化版本；接口变更必须更新文档和迁移说明。
- 运行时使用容器或明确的 rosdep/apt 锁定清单；仿真和实机配置分离。
