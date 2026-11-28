# Hunter130 AMP：第三步，动作时间采样器与判别器

代码由本项目独立实现，没有读取或复制厂家采样器、判别器及训练代码。数学形式采用AMP论文的最小二乘判别器、梯度惩罚及风格奖励：[AMP原论文](https://arxiv.org/html/2104.02180v2)。本项目的68维特征、网络大小和筛查方式是当前工程的选择，并非原论文的完整复现。

## 文件位置

| 文件 | 作用 |
|---|---|
| `src/hjn_lab/amp/sampler.py` | 连续时间采样、有效区间筛选、特征插值 |
| `src/hjn_lab/amp/discriminator.py` | 共享归一化、136维网络、损失、风格奖励、存档恢复 |
| `scripts/check_hunter130_amp_components.py` | 真实参考数据上的短时组件验证 |
| `tests/test_amp_components.py` | 时间边界、掩码、统计与优化器恢复测试 |
| `logs/amp_checks/components/` | 数值验证报告和判别器检查点，默认不上传GitHub |

## 直接运行

```bash
cd /home/huangjianing/robot_lab_clone
env -u PYTHONPATH .venv/bin/python scripts/check_hunter130_amp_components.py --device cuda
```

默认200次判别器更新、批量256、随机种子42。没有可用GPU时可用 `--device cpu`。`--output-dir /tmp/amp_components` 可另存检查结果。

这不是机器人训练指令：正样本来自参考文件；负样本通过人为改变关节角和速度生成，仅检查采样、学习、奖励及保存链路。分离这些容易的负样本不能证明步态改善、实际策略判别效果或泛化能力。正式训练必须用当前策略真实生成的帧对。

## 时间采样为什么不能直接取下一帧

当前环境 `sim.dt=0.005`、`decimation=4`，所以控制步长为0.02秒。参考数据每帧1/30秒，直接取下一帧会把约0.0333秒的运动误当作0.02秒。

`MotionTimeSampler`在一个有效连续段中随机选时刻t，分别计算t和t+0.02秒的特征。它根据 `valid_frames` 和 `valid_transitions` 划分连续段，只允许整段时间间隔都处于有效区域，不跨异常帧、禁止的帧间边、文件边界或首尾回环。

采样按“可用起始时间区间的时长”加权，较长有效区间得到相应更多样本，不默认强迫各文件等概率。只有所有区间都恰好容纳一个帧对时，才退化为离散起点采样。若没有足够长的有效段，会报错而不自动缩短时间间隔。

每次采样返回：

- `current`和`next`：各(N,68)，float32。
- `pairs`：两帧拼接(N,136)。
- `clip_ids`、`times`、`next_times`：来源及时间，时间计算使用float64。
- `pair_dt`：本采样器设定的时间间隔。

插值采用68维特征的分段线性近似，并重新单位化重力方向。它没有逐次重跑FK，因此插值端点位置和关节角之间可能有小幅几何误差，插值速度也不严格等于分段线性关节角的导数。不要把它视为新生成的精确动力学轨迹。若未来需要严格几何一致性，可进一步采用姿态插值后重新计算特征。

## 判别器在学习什么

输入是 `[当前68维, 下一时刻68维]`，网络为136→256→128→1，中间用ELU。输出D是实数评分，不是概率，目标是参考样本趋向+1、策略样本趋向-1。

采用下面的损失：

```text
分类损失 = 0.5 × mean((D参考 - 1)²) + 0.5 × mean((D策略 + 1)²)
梯度惩罚 = mean(||对归一化参考输入的 D 梯度||²)
总损失   = 分类损失 + 5 × 梯度惩罚
风格奖励 = clamp(1 - 0.25 × (D - 1)², 0, 1)
```

数值5和网络大小是初始配置，后续需用实际策略训练验证。惩罚限制判别器对输入的过度敏感，并不约束机器人自身速度。风格奖励不是任务奖励；怎样与速度跟踪、稳定性等奖励组合，要在PPO接入阶段明确。

参考域、策略域、当前帧、下一帧共用一套68维Welford均值/方差统计，分别归一化后再拼接，避免两边使用不同归一化规则。标准差下限0.01、归一化裁剪范围±10。调用奖励不会更新统计。正式 `update()` 默认合并参考和策略批次更新统计；组件验证为了固定前后评分尺度，先拟合统计后冻结。

优化器只更新判别器。输入策略帧对先detach，不通过判别器反传到策略网络。对PPO而言，风格奖励将作为采集到的数值奖励。梯度裁剪上限5，出现非有限损失或梯度会报错。

## 最小接口示例

```python
from pathlib import Path
from hjn_lab.amp.sampler import MotionTimeSampler
from hjn_lab.amp.discriminator import AmpDiscriminatorTrainer

folder = Path("src/hjn_lab/assets/data/motions/hunter130_amp/processed")
sampler = MotionTimeSampler([folder / "part1.npz", folder / "part2.npz"], pair_dt=0.02, device="cuda")
expert = sampler.sample(256)
trainer = AmpDiscriminatorTrainer(device="cuda")

# policy_current、policy_next须由真实策略按相同间隔执行产生，形状各为(256,68)。
# 接入PPO后才有这两个张量；此处仅说明调用位置。
metrics = trainer.update(expert.current, expert.next, policy_current, policy_next, pair_dt=0.02)
reward = trainer.model.style_reward(policy_current, policy_next)
```

`update`要求显式声明时间间隔并检查与配置一致；调用方仍有责任保证实际策略数据确实使用该时间间隔。结束/重置前后的状态不能配成一对。后续PPO适配必须处理终止状态与自动重置，避免把上一回合末帧和下一回合首帧连起来。

## 保存与验证结果

`trainer.checkpoint()`包含格式版本、网络配置、判别器参数、归一化统计、Adam状态及更新计数。恢复时核对网络配置与时间间隔。此组件检查点不是PPO策略检查点，也没有保存采样器的随机数状态或环境状态；完整训练恢复需在后续训练器中一起保存。

本次GPU200步验证：总损失约1.144→0.032；参考平均评分约+0.957，人工负样本约-0.969。参考风格奖励约0.999，人工负样本约0.073。重新加载检查点后奖励完全一致，所有检查通过。项目25项测试通过，包括恢复Adam状态后的下一次更新一致性。

现在已具备参考特征、仿真观测、时间采样器、共享归一化和判别器。下一步是独立的AMP/PPO训练适配：采集真实策略帧对、处理回合边界、计算组合奖励、交替更新PPO与判别器，并保存完整训练状态。该训练适配现已接入并完成短时验证，见 `docs/hunter130_amp_training.md`。
