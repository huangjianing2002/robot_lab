"""用相同固定指令、随机种子与起始扰动比较AMP策略；不修改训练配置。

包含确定性回放和一项随机探索测试。短时评估不能代替多种子长期评估。
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

import hjn_lab.tasks  # noqa: F401
from hjn_lab.amp.discriminator import AmpDiscriminatorTrainer
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_cfg import Hunter130AmpRunnerCfg
from hjn_lab.tasks.locomotion.config.hunter130.amp_env_cfg import Hunter130AmpEnvCfg


def evaluate(env, runner, common_model, steps, warmup, seed, vx, wz, stochastic):
    base = env.unwrapped
    command = base.command_manager.get_term("base_velocity")
    command.cfg.ranges.lin_vel_x = (vx, vx)
    command.cfg.ranges.lin_vel_y = (0.0, 0.0)
    command.cfg.ranges.ang_vel_z = (wz, wz)
    command.cfg.rel_standing_envs = 0.0
    command.cfg.heading_command = False
    base.seed(seed)
    obs, _ = env.reset()
    policy = runner.get_inference_policy()
    policy.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
    robot = base.scene["robot"]
    records, positions = [], []
    failures, terminations = 0, 0
    with torch.inference_mode():
        for step in range(steps):
            actions = policy(obs, stochastic_output=stochastic)
            obs, _, dones, extras = env.step(actions)
            policy.reset(dones)
            pair = extras["amp_transition"]
            if not torch.isfinite(pair["next"]).all():
                raise ValueError("评估时出现非有限状态")
            # 从末状态计算速度/姿态，避免读到重置后的状态。
            state = pair["next"]
            failures += int(base.reset_terminated.sum())
            terminations += int(dones.sum())
            if step < warmup:
                continue
            q = state[:, :23]
            # 场景传感器的body顺序可能与robot不同，按名字重新查找。
            sensor = base.scene.sensors["contact_forces"]
            sensor_ids, _ = sensor.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
            contact = sensor.data.current_contact_time.torch[:, sensor_ids] > 0
            own_style = runner.alg.amp_trainer.model.style_reward(pair["current"], pair["next"])
            common_style = common_model.style_reward(pair["current"], pair["next"])
            velocity = state[:, 58:61]
            desired = torch.tensor([vx, 0.0], device=env.device)
            yaw_error = (robot.data.root_link_ang_vel_w.torch[:, 2] - wz).abs()
            row = torch.stack(
                (
                    velocity[:, 0],
                    torch.linalg.vector_norm(velocity[:, :2] - desired, dim=1),
                    yaw_error,
                    state[:, 67],
                    torch.rad2deg(torch.asin(state[:, 64].clamp(-1, 1))),
                    (actions.abs() > 1).float().mean(1),
                    state[:, 23:46].square().mean(1).sqrt(),
                    own_style,
                    common_style,
                    (contact.sum(1) == 1).float(),
                ),
                dim=1,
            )
            records.append(row.cpu().numpy())
            positions.append(q.cpu().numpy())
    values = np.asarray(records)
    joints = np.asarray(positions)
    labels = [
        "forward_velocity_m_s",
        "planar_velocity_error_m_s",
        "yaw_error_rad_s",
        "root_height_m",
        "root_pitch_deg",
        "raw_action_clip_fraction",
        "joint_speed_rms_rad_s",
        "own_style_reward",
        "common_2999_style_reward",
        "single_support_fraction",
    ]
    return {
        "command_vx": vx,
        "command_wz": wz,
        "stochastic": stochastic,
        "seed": seed,
        "num_envs": env.num_envs,
        "duration_s": steps * base.step_dt,
        "failures_over_full_duration": failures,
        "terminations": terminations,
        "metrics_after_warmup": {label: float(values[:, :, i].mean()) for i, label in enumerate(labels)},
        "mean_joint_range_rad": np.ptp(joints, axis=0).mean(0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("logs/amp_checks/999_vs_2999/evaluation.json"))
    args = parser.parse_args()
    if args.num_envs <= 0 or not 0 <= args.warmup < args.steps:
        parser.error("需要正的环境数，且0 <= warmup < steps")
    cfg = Hunter130AmpEnvCfg()
    cfg.play_mode()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.physics = cfg.sim.physics.default
    cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)
    # 相同小扰动用于比较，避免同批环境完全重复；不恢复训练噪声。
    cfg.events.reset_robot_joints.params["position_range"] = (0.98, 1.02)
    cfg.events.reset_robot_joints.params["velocity_range"] = (-0.02, 0.02)
    agent = handle_deprecated_rsl_rl_cfg(Hunter130AmpRunnerCfg(), check_rsl_rl_version())
    results = []
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = RslRlVecEnvWrapper(gym.make("HJN-AMP-Hunter130", cfg=cfg), clip_actions=agent.clip_actions)
        try:
            runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
            final = torch.load(args.checkpoints[-1], map_location=agent.device, weights_only=False)
            common = AmpDiscriminatorTrainer(device=agent.device)
            common.load_checkpoint(final["amp"]["discriminator"])
            for path in args.checkpoints:
                runner.load(str(path), map_location=agent.device)
                trials = []
                for vx, wz, stochastic in [
                    (0.0, 0.0, False),
                    (0.3, 0.0, False),
                    (0.6, 0.0, False),
                    (0.3, 0.3, False),
                    (0.3, 0.0, True),
                ]:
                    result = evaluate(env, runner, common.model, args.steps, args.warmup, args.seed, vx, wz, stochastic)
                    trials.append(result)
                    print(
                        path.name,
                        vx,
                        wz,
                        stochastic,
                        result["metrics_after_warmup"],
                        "failures",
                        result["failures_over_full_duration"],
                        flush=True,
                    )
                results.append({"checkpoint": str(path), "trials": trials})
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"results": results, "scope": "fixed-command short diagnostic; not multi-seed gait certification"},
            indent=2,
        )
    )
    print("Saved", args.output)


if __name__ == "__main__":
    main()
