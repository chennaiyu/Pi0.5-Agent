# 初始代码地图

```text
pi05_agent/
├── config/
│   ├── sim.yaml                 # 仿真参数
│   └── real.yaml                # 实机参数与安全限制
├── docs/                        # 需求、架构、接口、测试、风险
├── launch/                      # ROS 2 launch 占位
├── src/pi05_agent/
│   ├── domain.py                # 状态、任务、观测、错误码
│   ├── ports.py                 # parser/planner/nav/vision 抽象接口
│   ├── orchestrator.py          # 可取消、可恢复的确定性任务编排
│   ├── tools.py                 # Agent/pi0.5 工具白名单与调用策略
│   └── providers.py              # fake provider，供仿真和单元测试
├── tests/
│   ├── test_orchestrator.py
│   └── test_tools.py
└── pyproject.toml
```

## 下一步拆包

当 ROS 2 环境冻结后，新增 `pi05_agent_msgs`、`pi05_agent_ros`、`pi05_agent_perception`、`pi05_agent_navigation`、`pi05_agent_runtime` 和 `pi05_agent_bringup`。当前核心包不依赖 ROS，便于在普通 Python CI 中测试。

## 当前明确禁止

- 未经策略门控的任意 Agent 工具。
- 从 Agent 直接访问电机接口。
- 在 ROS callback 中同步执行无界模型推理。
- 用低置信或过期图像宣称目标已找到。
