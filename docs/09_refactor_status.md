# 重构状态

当前工程已经从单一 `pi05_agent` Python 包拆为多个边界清晰的 ROS 2 包：

- `pi05_agent_core`：领域模型和 ports，不依赖 ROS。
- `pi05_agent_application`：搜索目标用例，不依赖 ROS。
- `pi05_agent_msgs`：Action、Message、Service 定义。
- `pi05_agent_perception`：视觉端口和感知适配器入口。
- `pi05_agent_navigation`：导航端口和 Nav2 适配器入口。
- `pi05_agent_bringup`：预留启动与配置包。

Fake provider 已放在 `tests/fakes`，不会部署到机器人。

当前版本明确不包含 pi0.5 包、模型运行时、配置或启动依赖。以后若需要模型，只能作为独立 adapter 接入 `GoalParser` 或 `VisionPort`，不能进入 core。

尚未完成的 ROS 2 工作：Action Server、真实 Nav2 Action Client、相机订阅/同步和 launch 文件。这些需要先确认 ROS 2 发行版与厂商接口。
