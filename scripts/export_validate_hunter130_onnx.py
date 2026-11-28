"""导出本项目AMP V2策略，并用ONNX Runtime与PyTorch逐步比较。

只导出actor和观测归一化；历史帧、动作裁剪和目标角度映射仍由外部程序负责。
使用真实仿真观测对照，且将ONNX动作送回仿真，验证闭环接口。
"""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

import hjn_lab.tasks  # noqa: F401
from hjn_lab.tasks.locomotion.config.hunter130.agents.rsl_rl_amp_cfg import Hunter130AmpV2RunnerCfg
from hjn_lab.tasks.locomotion.config.hunter130.amp_env_cfg import Hunter130AmpV2EnvCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps必须大于0")
    checkpoint = args.checkpoint.resolve()
    output = (args.output or checkpoint.parent / "exported_verified").resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 避免失败重跑后把旧的成功报告误认为本次结果。
    report_path = output / "validation.json"
    report_path.write_text(json.dumps({"passed": False, "status": "running"}))
    cfg = Hunter130AmpV2EnvCfg()
    # BaseLoader只读YAML值，不执行配置中的Python标签。
    training = yaml.load((checkpoint.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    current = yaml.load(yaml.dump(cfg.to_dict()), Loader=yaml.BaseLoader)
    for key in ("actions", "observations"):
        if training[key] != current[key]:
            raise ValueError(f"当前{key}与训练快照不同，禁止盲目导出")
    cfg.play_mode()
    cfg.seed = 42
    cfg.scene.num_envs = 4
    cfg.sim.physics = cfg.sim.physics.default
    agent = handle_deprecated_rsl_rl_cfg(Hunter130AmpV2RunnerCfg(), check_rsl_rl_version())
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = RslRlVecEnvWrapper(gym.make("HJN-AMP-Hunter130-V2", cfg=cfg), clip_actions=agent.clip_actions)
        try:
            runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(checkpoint), map_location=agent.device)
            policy = runner.get_inference_policy()
            # 官方接口内部使用actor.as_onnx和torch.onnx.export(opset=18)。
            runner.export_policy_to_onnx(str(output), filename="policy.onnx")
            model_path = output / "policy.onnx"
            # PyTorch新导出器可能把权重另存为.onnx.data；合并成单文件便于迁移。
            graph = onnx.load(str(model_path), load_external_data=True)
            onnx.save_model(graph, str(model_path), save_as_external_data=False)
            weights_path = output / "policy.onnx.data"
            if weights_path.exists():
                weights_path.unlink()
            onnx.checker.check_model(str(model_path), full_check=True)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
            obs = env.get_observations()
            observations, expected_outputs, actual_outputs = [], [], []
            terminated = 0
            with torch.inference_mode():
                for _ in range(args.steps):
                    # ONNX静态batch=1，4个机器人的观测逐个输入。
                    x = obs["policy"].detach().cpu().numpy().copy()
                    expected = policy(obs).detach().cpu().numpy().copy()
                    actual = np.concatenate([session.run(["actions"], {"obs": row[None]})[0] for row in x])
                    if not np.isfinite(actual).all():
                        raise ValueError("ONNX动作含NaN/Inf")
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
                    observations.append(x)
                    expected_outputs.append(expected)
                    actual_outputs.append(actual)
                    # 这里使用ONNX动作，而非PyTorch动作，推进仿真。
                    obs, rewards, dones, extras = env.step(torch.as_tensor(actual, device=agent.device))
                    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(rewards).all():
                        raise ValueError("ONNX闭环仿真状态不正常")
                    terminated += int(dones.sum())
            x, expected, actual = map(np.concatenate, (observations, expected_outputs, actual_outputs))
            np.savez_compressed(
                output / "validation_samples.npz", observations=x, pytorch_actions=expected, onnx_actions=actual
            )
            delta = np.abs(expected - actual)
            action = cfg.actions.joint_position
            metadata = {
                "task": "HJN-AMP-Hunter130-V2",
                "policy_dt": env.unwrapped.step_dt,
                "input_name": session.get_inputs()[0].name,
                "input_shape": session.get_inputs()[0].shape,
                "output_name": session.get_outputs()[0].name,
                "output_shape": session.get_outputs()[0].shape,
                "normalization_inside_onnx": True,
                "history_inside_onnx": False,
                "history_length": cfg.observations.policy.history_length,
                "history_order": cfg.observations.policy.history_order,
                "within_term_time_order": "oldest_to_newest",
                "observation_terms": env.unwrapped.observation_manager.active_terms["policy"],
                "joint_order": action.joint_names,
                "clip_actions": agent.clip_actions,
                "target_offset": action.offset,
                "target_scale": action.scale,
                "target_clip": action.clip,
                "action_formula": "clip(offset + scale * clip(raw_action, -1, 1), target_clip)",
                "last_action_note": "History last_action uses wrapper-clipped actions, before joint scaling.",
                "configuration_note": "Training YAML snapshots included; sensor/PD interfaces remain external.",
            }
            (output / "policy_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            for name in ("agent.yaml", "env.yaml"):
                shutil.copy2(checkpoint.parent / "params" / name, output / ("training_" + name))
            report = {
                "passed": True,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "onnx_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "samples": len(x),
                "closed_loop_steps": args.steps,
                "num_envs": 4,
                "episode_ends": terminated,
                "max_absolute_error": float(delta.max()),
                "mean_absolute_error": float(delta.mean()),
                "atol": 1e-4,
                "rtol": 1e-4,
                "input_shape": list(x.shape),
                "output_shape": list(actual.shape),
                "onnxruntime": ort.__version__,
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "rsl_rl": importlib.metadata.version("rsl-rl-lib"),
                "scope": "Numerical equivalence and finite ONNX simulation test; not hardware readiness.",
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
