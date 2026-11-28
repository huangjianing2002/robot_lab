# Hunter130 AMP：第四步，接入真实PPO训练

新增独立任务 `HJN-AMP-Hunter130`。AMP接口、回合边界处理与回放由本项目实现，PPO复用当前安装的RSL-RL；没有复制厂家的训练实现。原 `HJN-Velocity-Hunter130` 普通PPO任务保持原来的配置。

## 现在真正连接起来的流程

```text
PPO策略输出动作 → 物理仿真执行0.02秒 → 采集真实68维末状态
         ↓                                  ↓
真实策略帧对进入回放                  判别器计算风格奖励
         ↓                                  ↓
与参考时间帧对训练判别器        任务奖励 + 风格奖励 → PPO更新
```

采集一个rollout期间，判别器和归一化统计保持固定。先按该rollout的组合奖励更新PPO，再更新判别器，供下一个rollout使用。正式链路不调用人工扰动负样本函数。

当前沿用V2的速度跟踪、稳定性和步态等奖励，在此基础上叠加AMP，并非删除人工任务奖励后的纯模仿方案。没有参考姿态随机初始化，初始状态仍使用现有环境reset。这些是第一版待训练评估的设计选择。

## 文件位置

| 文件 | 作用 |
|---|---|
| `src/hjn_lab/amp/environment.py` | 捕获真实策略帧对与重置前末状态 |
| `src/hjn_lab/amp/replay.py` | 有界真实策略帧对回放 |
| `src/hjn_lab/amp/ppo.py` | 组合奖励、PPO/判别器交替更新和持久化 |
| `src/hjn_lab/tasks/locomotion/config/hunter130/amp_env_cfg.py` | 独立AMP环境配置 |
| `src/hjn_lab/tasks/locomotion/config/hunter130/agents/rsl_rl_amp_cfg.py` | AMP/PPO超参数和权重 |
| `scripts/check_hunter130_amp_checkpoint.py` | 有限步模型加载/执行检查 |
| `tests/test_amp_training.py` | 回合边界、奖励尺度、回放存档与任务隔离测试 |

## 怎样启动

先做短训练：

```bash
cd /home/huangjianing/robot_lab_clone
env -u PYTHONPATH UV_NO_SYNC=1 ./hjn_lab.sh -t \
  --task HJN-AMP-Hunter130 --num_envs 64 --max_iterations 20 \
  --seed 42 --visualizer none --run_name amp_first_check
```

准备进行较长训练时：

```bash
env -u PYTHONPATH UV_NO_SYNC=1 ./hjn_lab.sh -t \
  --task HJN-AMP-Hunter130 --num_envs 1024 --max_iterations 1000 \
  --seed 42 --visualizer none --run_name amp_v1_1024
```

这是新训练，不会自动加载之前的普通PPO策略。`UV_NO_SYNC=1`使用当前已安装环境；新电脑仍需先按项目依赖安装环境。当前仅验证Newton、单GPU、无RND/对称增强。

日志和模型位于 `logs/rsl_rl/hunter130_amp/<运行时间和名称>/`，与普通PPO分开。保存间隔继承原配置100轮，训练正常结束时还会保存最后一轮。检查点可能包含十几MB的策略回放，logs默认不上传GitHub。

## 奖励与初始超参数

```text
组合奖励 = 1.0 × 原任务每步奖励 + 5.0 × 0.02 × 风格奖励
```

风格奖励范围0～1，单步贡献范围0～0.1。乘控制步长是为了让它与RewardManager按时间积分的奖励尺度相容；不是额外放大为5分/步。5.0是初始权重，尚未证明最优。

每个PPO rollout仍为每环境24步。每轮更新判别器4次，每批256对；策略回放容量32768对。参考和策略的时间间隔必须一致，接口会检查。归一化首次以参考和真实策略状态初始化，以后只在判别器更新阶段更新。

## 为什么单独处理自动重置

底层环境在返回step结果之前会重置摔倒/超时机器人。如果直接读step返回后的姿态，会把“摔倒前”和“已重新站好的姿态”连在一起。

AMP环境在 `_reset_idx` 调用底层重置前截获末状态，替换该步对应的next特征。终止帧对可以进入判别器回放，用于学习失败动作；但下一步起点来自新回合的真实重置状态，不跨回合拼接。接口会检查每个done环境是否捕获了末状态。

## 续训与回放

续训时在同一训练命令后添加 `--checkpoint` 和具体的 `model_*.pt` 路径。`--max_iterations`表示这次额外执行多少轮，不是总训练轮数。检查点保存策略、价值网络及PPO优化器、判别器及其优化器、共享归一化、策略回放、参考采样随机数状态、Torch随机数状态和AMP累计更新数；参考数据内容与主要AMP配置不匹配时会拒绝加载。

路径允许迁移到另一台电脑，但参考NPZ的内容必须一致。环境物理状态没有快照，恢复后环境重新reset，因此属于功能性续训，不承诺逐步完全复现中断前的物理轨迹。续训轮次起点使用已完成的AMP/PPO更新次数，避免重复编号。

回放示例（把检查点路径替换为自己的实际文件）：

```bash
env -u PYTHONPATH UV_NO_SYNC=1 ./hjn_lab.sh -p \
  --task HJN-AMP-Hunter130 --num_envs 4 --checkpoint /实际路径/model_999.pt
```

有限步无窗口验证：

```bash
env -u PYTHONPATH .venv/bin/python scripts/check_hunter130_amp_checkpoint.py \
  --checkpoint /实际路径/model_999.pt --steps 32
```

组件测试生成的 `discriminator_check.pt`只有判别器，不能拿它当机器人策略。普通PPO检查点也不能冒充AMP完整检查点。

## 怎样观察训练

```bash
env -u PYTHONPATH .venv/bin/tensorboard --logdir logs/rsl_rl/hunter130_amp --port 6006
```

浏览器访问 `http://localhost:6006`。主要看：

- `AMP/task_reward`、`AMP/style_reward`、`AMP/style_contribution`、`AMP/combined_reward`：分清任务表现和风格评分。
- `Loss/amp_loss`、`Loss/amp_gradient_penalty`、`Loss/amp_expert_score`、`Loss/amp_policy_score`：判别器是否更新、是否过度分离。
- `Train/mean_episode_length`、速度误差、终止原因和策略回放：判断是否真正改善行走。

Episode_Reward仍来自原任务RewardManager；Train/mean_reward记录组合奖励。日志里的回放大小、终止帧对计数按采集步聚合，精确累计值以检查点中的AMP状态为准。只看风格奖励变高不能证明走得更好。

## 已完成的实际检查

- 64环境训练3轮，真实回放4608对，判别器更新12次，处理85次终止。
- 从该检查点恢复再训练2轮，累计5轮、判别器20次、回放7680对。
- 加载AMP检查点，在4环境执行32步策略回放，状态和动作有限。
- 1024环境完成2轮短训练，验证实际并行规模和环形回放容量。
- 项目29项测试通过。

这些验证证明接口能训练、存档、恢复和执行，不能证明几轮内已学会稳定行走。正式步态质量仍需较长训练、曲线与回放对比。
