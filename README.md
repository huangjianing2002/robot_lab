# robot_lab：G1 平地行走练习项目

基于 [Green-Fr0g/z_lab](https://github.com/Green-Fr0g/z_lab) 精简，保留宇树 G1 29 自由度的平地速度跟踪强化学习任务。使用 Isaac Lab 3.0.0、Python 3.12 和 RSL-RL PPO。

唯一的项目任务：`ZLab-Velocity-Unitree-G1`。不包含 DR02、G1 23 自由度、动作模仿或 AMP 数据。

## 先认识文件

| 文件 | 用途 |
| --- | --- |
| `src/z_lab/assets/robots/g1.py` | 模型路径、初始姿态、关节顺序和执行器参数 |
| `src/z_lab/assets/data/models/g1/` | G1 USD 模型和全部本地组合层 |
| `src/z_lab/tasks/locomotion/locomotion_env_cfg.py` | 公共观测、动作、奖励、重置和终止条件 |
| `src/z_lab/tasks/locomotion/mdp/rewards.py` | 自定义奖励函数 |
| `src/z_lab/tasks/locomotion/config/g1/velocity_env_cfg.py` | G1 奖励权重、速度范围和平地配置 |
| `src/z_lab/tasks/locomotion/config/g1/agents/rsl_rl_ppo_cfg.py` | PPO 和网络参数 |
| `pyproject.toml` / `uv.lock` | 依赖声明和锁定版本 |

目录名是 `robot_lab`，Python 包名仍为 `z_lab`，因此保留原来的代码导入和任务名称。为了保持锁文件一致，保留上游依赖声明和可选 extras；这些可选项不代表已经包含对应的任务或安装了全部依赖。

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

此目录是独立副本，未复制原项目的 `.git`、`.venv`、日志或凭据，也尚未初始化自己的 Git 仓库或上传。初始化前，在此目录执行 Git 命令仍可能找到父目录的仓库；先完成后续的 `git init` 教学，再进行 add、commit 和 push。

USD 模型由 `.gitattributes` 指定使用 Git LFS。训练结果默认保存到 `logs/`，被 `.gitignore` 忽略；需要继续训练或回放时单独传输检查点。每次训练前可用 `git rev-parse HEAD` 记录代码版本。

原项目版权说明见 `LICENSE`，复制时保留了源文件的既有版权说明。

学习记录：已完成 Git 仓库初始化、SSH 认证和首次上传。