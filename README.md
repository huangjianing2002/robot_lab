# robot_lab：G1 与 Hunter130 平地行走项目

基于 [Green-Fr0g/z_lab](https://github.com/Green-Fr0g/z_lab) 精简，保留宇树 G1 29 自由度的平地速度跟踪强化学习任务。使用 Isaac Lab 3.0.0、Python 3.12 和 RSL-RL PPO。

已注册 `ZLab-Velocity-Unitree-G1`（29 自由度）与 `HJN-Velocity-Hunter130`（23 自由度）两个平地速度跟踪任务。不包含 DR02、G1 23 自由度、动作模仿或 AMP 任务。

## 先认识文件

| 文件 | 用途 |
| --- | --- |
| `src/hjn_lab/assets/robots/g1.py` | 模型路径、初始姿态、关节顺序和执行器参数 |
| `src/hjn_lab/assets/data/models/g1/` | G1 USD 模型和全部本地组合层 |
| `src/hjn_lab/tasks/locomotion/locomotion_env_cfg.py` | 公共观测、动作、奖励、重置和终止条件 |
| `src/hjn_lab/tasks/locomotion/mdp/rewards.py` | 自定义奖励函数 |
| `src/hjn_lab/tasks/locomotion/config/g1/velocity_env_cfg.py` | G1 奖励权重、速度范围和平地配置 |
| `src/hjn_lab/tasks/locomotion/config/g1/agents/rsl_rl_ppo_cfg.py` | PPO 和网络参数 |
| `pyproject.toml` / `uv.lock` | 依赖声明和锁定版本 |

Python 包名为 `hjn_lab`，所有项目内导入与资产路径均使用此包。任务 ID 继续使用 `ZLab-Velocity-Unitree-G1`，便于沿用已有命令。保留上游可选依赖声明，不代表已安装全部可选依赖。

## 新电脑首次准备

安装 Git、Git LFS、uv，并确保 GPU、驱动支持所选的 Isaac Lab 后端。在克隆自己的仓库后，进入此项目根目录执行：

```bash
git lfs install
git lfs pull
uv sync --locked --extra rsl-rl
```

首次下载依赖需要网络。不要从其他电脑直接复制 `.venv`。如果还未初始化 Git，文件夹中的模型已经是真实文件，无需先执行 `git lfs pull`；初始化和上传步骤将在 Git 练习中完成。

项目默认使用 Newton MJWarp 物理后端。代码还包含可选的 PhysX 后端配置，使用其他后端时需安装对应 extra，且训练行为可能不同。

## 检查、短训练和正式训练

```bash
# 注册、平地配置、关节与模型检查（不启动仿真）
uv run pytest

# 列出环境，找到 ZLab-Velocity-Unitree-G1
./hjn_lab.sh -l

# GPU 上先运行一次短训练，确认完整链路
./hjn_lab.sh -t --task ZLab-Velocity-Unitree-G1 --num_envs 16 --max_iterations 2

# 短训练成功后再扩大规模；默认配置使用 4096 个并行环境
./hjn_lab.sh -t --task ZLab-Velocity-Unitree-G1

# 播放指定检查点
./hjn_lab.sh -p --task ZLab-Velocity-Unitree-G1 --checkpoint <检查点路径>
```

当前模型包含 `OmniPBR.mdl` 材质引用，场景还使用 NVIDIA 在线材质和天空纹理。这些运行时资源不在本目录里，首次使用时需确认所选后端能够解析或下载。静态检查通过不等于 GPU 训练已经成功。

## Git 练习注意事项

此项目有独立的 Git 仓库。修改后先检查差异，再选择文件提交和上传；`.venv`、日志和凭据不应提交。

USD 模型由 `.gitattributes` 指定使用 Git LFS。训练结果默认保存到 `logs/`，被 `.gitignore` 忽略；需要继续训练或回放时单独传输检查点。每次训练前可用 `git rev-parse HEAD` 记录代码版本。

原项目版权说明见 `LICENSE`，复制时保留了源文件的既有版权说明。

学习记录：已完成 Git 仓库初始化、SSH 认证和首次上传。
## Python 包改名说明

Python 包已从上游名称改为 `hjn_lab`，资产根目录常量为 `HJN_LAB_ASSETS_DIR`。在更新了此次改名的其他电脑上，执行 `uv sync --locked --extra rsl-rl --extra importers` 重建安装入口。不要手动修改 `.venv` 中的包文件。

如果终端加载过 ROS Humble 的 Python 3.10 环境，pytest 可能误加载 ROS 测试插件。可以只对本次命令隔离外部 Python 路径，不改变终端的 ROS 配置：

```bash
env -u PYTHONPATH uv run --extra importers pytest -q
```

G1 的任务 ID 保留为 `ZLab-Velocity-Unitree-G1`；Python 包名和任务 ID 是不同的概念。原项目来源链接保留原始名称以便追溯。

## Hunter130 23 自由度适配

已按厂家训练版本准备 23 自由度 USD 与 `HUNTER130_CFG`。接口差异、转换方法与验证命令见 [适配说明](docs/hunter130_isaaclab3_migration.md)。原硬件 25 自由度资产保留，当前 Hunter130 配置不使用它。Hunter130 正式任务为 `HJN-Velocity-Hunter130`，运行方法见下文。

## Hunter130 训练与回放

```bash
# 首先进行运行检查；两轮不能训练出成熟步态
./hjn_lab.sh -t --task HJN-Velocity-Hunter130 --num_envs 16 --max_iterations 2

# 正式实验示例，显存不足时减少 num_envs
./hjn_lab.sh -t --task HJN-Velocity-Hunter130 --num_envs 256 --max_iterations 1000

# 选择 Hunter130 的检查点回放，不能使用 G1 的检查点
./hjn_lab.sh -p --task HJN-Velocity-Hunter130 --num_envs 1 --checkpoint <检查点路径>

# 不开窗口，加载检查点验证 32 步
uv run python scripts/check_hunter130_policy.py --checkpoint <检查点路径>
```

V2 结果保存在 `logs/rsl_rl/hunter130_flat/<时间>_v2/`，与 G1 日志分开；已有 V1 日志保留。
环境默认 1024 个并行实例、20 秒回合、50 Hz 策略控制（200 Hz 仿真）；默认 PPO 上限 3000 轮，每 100 轮保存。
23 个动作与关节观测使用明确的相同顺序；RSL-RL 原始动作裁剪至 [-1, 1]。V2 目标关节位置为厂家默认姿态加 `scale * action` rad：hip pitch/knee 的 scale 为 0.5，hip roll 为 0.12，ankle roll 为 0.15，其余关节为 0.25。
策略观测使用 5 帧历史，新增步态时钟后共 400 维；critic 额外观察身体线速度，共 415 维。
初始训练速度范围：前进 0~0.6 m/s、侧向 -0.15~0.15 m/s、转向 -0.3~0.3 rad/s；5% 站立指令。
第一版关闭地形和速度课程、外部推力、附加质量扰动；保留 0.6~1.0 摩擦随机化。回放关闭观测噪声和摩擦随机化。
当前使用 [V2 迈步调整方案](docs/hunter130_rewards_v2.md)，需从头训练并与 V1 比较；通过运行检查不代表步态已经改善。[V1 初始设计](docs/hunter130_rewards_v1.md) 保留为历史说明，对应 Git 标签 `hunter130-v1`。

当前 V2 步态修订新增 0.8 秒步态时钟、交替接触、摆动脚离地及脚间距约束，运行名为 `v2_gait_1024`。旧检查点输入维度和动作 scale 与当前配置不同，不能直接用当前配置回放或续训。前一版源码已备份到对应训练目录的 `source_before_1024_revision/`；旧检查点及其 `params/` 均保留。
