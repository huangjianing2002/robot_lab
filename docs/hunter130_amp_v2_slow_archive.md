# Hunter130 AMP V2：慢速步态实验

V2 是待正式训练验证的候选方案，历史慢速版本现使用任务名 `HJN-AMP-Hunter130-V2-Slow`。
旧任务 `HJN-AMP-Hunter130` 继续用于旧模型回放；普通 PPO 配置未修改。

## 修改位置

- `src/hjn_lab/tasks/locomotion/config/hunter130/amp_env_cfg.py`：新增 V2 子类；逐关节动作中心/幅度/裁剪，前进速度 0.25–0.45 m/s、横向和转向指令为零，取消固定步频观测与两个相位奖励，降低静态姿态约束。
- `src/hjn_lab/tasks/locomotion/config/hunter130/agents/rsl_rl_amp_cfg.py`：新增 V2 子类；探索标准差初值 0.3、范围 0.05–0.6，熵系数 0.002，单独实验目录和参考文件。模仿权重仍为 5，判别器每轮仍更新 4 次。
- `src/hjn_lab/tasks/locomotion/config/hunter130/__init__.py`：注册 V2 任务。
- `scripts/prepare_hunter130_amp_v2.py`：生成独立参考数据和动作范围报告。
- `tests/test_amp_v2.py`：配置隔离、姿态保持、速度缩放及真实采样时间间隔检查。

## 动作与数据

目标角度 = 中心 + 幅度 × clip(策略输出, -1, 1)。范围覆盖参考有效帧的 1%–99% 分位区间和默认站姿，额外留 0.05 rad 余量，最后限制到 URDF 软限位。目标范围不是实际物理角度绝对边界，实际角度仍由仿真动力学决定。

半速数据保存至 `src/hjn_lab/assets/data/motions/hunter130_amp/processed_v2_slow/`。生成方式：

```bash
env -u PYTHONPATH UV_NO_SYNC=1 uv run python scripts/prepare_hunter130_amp_v2.py
```

帧间隔从 1/30 秒变为 1/15 秒，关节角速度、根线速度、根角速度都乘 0.5；关节角度、根位姿、末端相对位置和质量掩码保留。AMP 仍按真实控制间隔 0.02 秒采样帧对。原始数据不覆盖。

这是运动学时间缩放，无法保证慢速轨迹本身动力学可行。参考包含不同速度和转弯，半速处理也不会把它们变成纯直行，后续若仍有冲突需筛选匹配的参考片段。AMP 鼓励步态风格相似，并不保证逐帧一致。

标准差上限可抑制探索噪声过大，但不限制策略均值，因此仍应检查动作饱和。自碰撞沿用原机器人设置，不能据此声称已消除穿模。

## 正式训练与回放

从新策略开始，不带旧 checkpoint；V2 动作映射与观测维度已经改变。

```bash
env -u PYTHONPATH UV_NO_SYNC=1 ./hjn_lab.sh -t --task HJN-AMP-Hunter130-V2-Slow --num_envs 1024 --max_iterations 3000 --seed 42 --visualizer none --run_name v2_slow_1024
```

每 100 轮保存模型。用同一任务分别回放新运行中的 `model_1999.pt` 和 `model_2999.pt`，比较步态、速度跟踪、躯干姿态和脚底滑动。

```bash
./hjn_lab.sh -p --task HJN-AMP-Hunter130-V2-Slow --num_envs 4 --checkpoint <新运行目录/model_2999.pt> --real-time
uv run tensorboard --logdir logs/rsl_rl/hunter130_amp_v2 --port 6006
```

旧 V1 模型仍使用旧任务，不可用 V2 解释旧动作。新任务的数据/版本标识会阻止误续训 V1。

## 本次验证

- V2、AMP训练接入、采样器/判别器相关测试共 12 项通过。
- 1024 环境、seed 42、3 轮实际 GPU 训练通过，保存 `logs/rsl_rl/hunter130_amp_v2/2026-11-03_20-11-34_v2_smoke/model_2.pt`。
- 重新加载该检查点，4 个环境运行 32 步通过；报告 `logs/amp_checks/v2_checkpoint_report.json`。
- `scripts/check_hunter130_amp_checkpoint.py` 新增 `--task HJN-AMP-Hunter130-V2` 支持。
- 动作范围有效参考角度平均逐关节覆盖率 99.16%。

以上验证仅证明配置、采样、训练、保存和回放链路可用，不代表已学会稳定步态。正式 3000 轮训练尚未启动。
