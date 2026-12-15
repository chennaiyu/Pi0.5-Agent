# AutoDL GPU 一键部署与 LIBERO 实测运行手册

> 推荐实例：**单卡 RTX 4090 / 4090D（24 GB）**，CPU $\ge 12$ 核，数据盘 `/root/autodl-tmp` 预留 $\ge 80\text{ GB}$。  
> 核心省钱技巧：**装环境、下数据集与模型权重全在「无卡模式开机（¥0.1/h）」完成，全通后再切回 4090 跑实验。**

---

## 一、第一步：无卡模式开机配环境（约 ¥0.5）

1. 在 AutoDL 租一台 **RTX 4090 / 4090D**（基础镜像选 PyTorch 2.x + CUDA 12.1），开机后立刻关机，点击实例右侧 **「更多 → 无卡模式开机」**。
2. SSH 登录后拉取代码到数据盘并执行一键安装脚本：
   ```bash
   source /etc/network_turbo
   cd /root/autodl-tmp
   git clone git@github.com:chennaiyu/Pi0.5-Agent.git
   # 或使用 HTTPS: git clone https://github.com/chennaiyu/Pi0.5-Agent.git
   cd Pi0.5-Agent
   bash scripts/autodl_setup.sh
   ```
3. 脚本会自动完成：
   - 将 `HF_HOME`、`TORCH_HOME`、`PIP_CACHE_DIR` 全部定向到 `/root/autodl-tmp`（不爆 30 GB 系统盘）；
   - 创建 `pi05_gpu` Conda 环境，安装 PyTorch CUDA、MuJoCo、`lerobot[smolvla]`、`LIBERO` 与本项目 5 个可编辑子包；
   - 预下载 `lerobot/smolvla_base` 权重（如需换成社区已在 LIBERO 微调好的权重，可传 `MODEL_ID=<hf_repo_id> bash scripts/autodl_setup.sh`）。

---

## 二、第二步：切换 4090 开机跑 LIBERO 闭环评测

1. 关机并以正常 **RTX 4090 模式开机**。
2. 强烈建议先开 `tmux` 防止断网中断实验，然后一键拉起 GPU 服务端 + LIBERO 双系统闭环评测：
   ```bash
   tmux new -s libero_eval
   cd /root/autodl-tmp/Pi0.5-Agent
   # 首次冒烟验证（5 个任务，约 10-15 分钟）
   SUITE=libero_spatial TASKS=5 CAL_EPISODES=10 MAX_STEPS=120 bash scripts/autodl_run_libero.sh
   ```
3. 正式全量长跑（跑完自动关机防多扣费）：
   ```bash
   AUTO_SHUTDOWN=1 SUITE=libero_10 TASKS=10 CAL_EPISODES=20 MAX_STEPS=200 \
     VISUAL_ENCODER=dinov2 bash scripts/autodl_run_libero.sh
   ```

---

## 三、产出文件说明（均保存在 `/root/autodl-tmp/results/`）

- `libero_eval.jsonl`：逐 Episode 追加落盘的完整实验原始记录（含成功率、误报率、漏检率、恢复率、VLM 调用次数、端到端耗时、故障归因类型），断电可断点续分析；
- `libero_ablation_table.md`：自动聚合生成的 Markdown 消融对比表；
- `vla_server.log` & `eval_stdout.log`：服务端推理日志与评测终端日志。

---

## 四、本地 CPU 离线预演（上云前必跑）

在花钱开 4090 之前，可先在本机纯 CPU 运行 `--dry-run` 验证整套闭环脚本零语法/协议错误：

```powershell
cd d:\10_Projects\AI\Pi0.5-Agent
.\.venv\Scripts\python.exe scripts\run_libero_dual_system.py --dry-run --tasks 4 --cal-episodes 6
```

---

- 返回文档总目录：[docs/README.md](../README.md) · 论文框架提案：[05_paper_proposal_draft.md](../research/05_paper_proposal_draft.md)
