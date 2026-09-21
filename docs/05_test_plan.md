# 仿真与实机测试计划

## 测试层级

- Unit: 状态转换、候选点去重、超时/重试、schema 校验、策略门控。
- Component: parser、vision provider、Nav2 adapter、world model，各使用 fake provider。
- Integration simulation: Gazebo + Nav2 + fake/realistic camera，注入导航失败、遮挡、延迟、模型不可用。
- Hardware-in-loop: 实机低速、禁用机械臂动作、急停可用，逐步开放底盘能力。
- Field acceptance: 固定地图与目标集，记录成功率、误报率、搜索时间、导航里程、恢复次数。

## 质量门槛

- 所有 P0 单元测试通过。
- 仿真验收场景连续运行 30 次，无状态机死锁。
- 所有 Action 可取消，超时后无悬挂 worker。
- pi0.5 不可用时任务有确定性降级行为。
- 实机测试前完成安全评审、速度限制、急停和日志检查。
