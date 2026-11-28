# Hunter130 AMP V2：原速与左右腿范围修订

仍使用 `HJN-AMP-Hunter130-V2`，这是用户要求的 V2 内修改。

## 当前设置

- 参考动作恢复原速，帧间隔 1/30 秒，全部 68 维特征与原 processed 数据一致。
- 速度指令恢复原配置：前进 0–0.6 m/s、横向 ±0.15 m/s、偏航 ±0.3 rad/s，5% 站立环境。这不是匀速 0.6 m/s。
- 左右腿目标范围按 URDF 轴镜像匹配：pitch/knee 同号，roll/yaw 反号；取共同软限位内的合并范围。髋偏航中心设为零。
- 保留 V2 的受限探索、摆臂空间和取消固定步频奖励等设置。
- 参考轨迹本身未做镜像增强，当前没有步长对称奖励。动作空间对称不保证最终步长相等；转弯时左右步长不同也可能合理，应在零转向、固定前进速度下比较。

动作参数由 `scripts/prepare_hunter130_amp_v2.py` 生成，保存到 `src/hjn_lab/assets/data/motions/hunter130_amp/processed_v2/preparation.json`。当前有效参考角度平均逐关节覆盖率 99.30%。代码集中在 `amp_env_cfg.py`、`agents/rsl_rl_amp_cfg.py` 与准备脚本。

## 重新训练

动作映射已改变，不加载旧慢速检查点；参考数据与配置版本检查也会阻止误续训。

```bash
cd /home/huangjianing/robot_lab_clone
env -u PYTHONPATH UV_NO_SYNC=1 ./hjn_lab.sh -t --task HJN-AMP-Hunter130-V2 --num_envs 1024 --max_iterations 3000 --seed 42 --visualizer none --run_name v2_normal_symmetric_1024
```

新结果仍在 `logs/rsl_rl/hunter130_amp_v2/`，用运行名区分版本。

```bash
./hjn_lab.sh -p --task HJN-AMP-Hunter130-V2 --num_envs 4 --checkpoint <新运行目录/model_2999.pt> --real-time
```

## 旧慢速模型回放

慢速环境和训练配置已另存到 `amp_v2_slow_env_cfg.py` 与 `agents/rsl_rl_amp_v2_slow_cfg.py`，历史参考数据不覆盖。旧慢速模型请用专用入口：

```bash
./hjn_lab.sh -p --task HJN-AMP-Hunter130-V2-Slow --num_envs 4 --checkpoint logs/rsl_rl/hunter130_amp_v2/2026-11-03_20-15-26_v2_slow_1024/model_2999.pt --real-time
```

旧慢速配置的原理和验证记录见 `hunter130_amp_v2_slow_archive.md`。本次仅做短时训练验证，正式 3000 轮尚未启动。
