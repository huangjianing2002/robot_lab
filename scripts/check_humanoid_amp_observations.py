"""将 Humanoid (27-DOF) AMP 参考状态写入真实 Newton 模型，逐帧核对 76 维 GPU 观测。

多环境采用不同世界平移和航向，验证根局部特征与世界坐标无关。
运行：env -u PYTHONPATH .venv/bin/python scripts/check_humanoid_amp_observations.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate

from hjn_lab.amp.observations import HumanoidAmpObservation
from hjn_lab.amp.reference import HUMANOID_AMP_SCHEMA_VERSION, make_feature_slices
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.humanoid import HUMANOID_CFG, HUMANOID_DOF_ORDER
from hjn_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg


@configclass
class HumanoidAmpCheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    robot = HUMANOID_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def load_checked_clip(path):
    dof = len(HUMANOID_DOF_ORDER)
    feature_dim = 2 * dof + 22
    with np.load(path, allow_pickle=False) as data:
        clip = {k: data[k].copy() for k in data.files}
    if (
        str(clip["schema_version"]) != HUMANOID_AMP_SCHEMA_VERSION
        or tuple(clip["joint_names"].tolist()) != HUMANOID_DOF_ORDER
    ):
        raise ValueError("特征版本或关节顺序不一致，请重新运行 scripts/prepare_humanoid_amp.py")
    n = len(clip["features"])
    expected_shapes = {
        "features": (n, feature_dim),
        "joint_positions": (n, dof),
        "joint_velocities": (n, dof),
        "root_positions": (n, 3),
        "root_quaternions_xyzw": (n, 4),
    }
    for key, shape in expected_shapes.items():
        if clip[key].shape != shape or not np.isfinite(clip[key]).all():
            raise ValueError(f"无效数组: {key}")
    return clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--max-frames", type=int, default=0, help="每段最多核对帧数；0为全部")
    parser.add_argument("--output", type=Path, default=Path("logs/amp_checks/humanoid_observation_report.json"))
    parser.add_argument("--tolerance", type=float, default=2e-4, help="逐分量绝对误差阈值")
    args = parser.parse_args()
    if args.max_frames < 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("max-frames须非负，tolerance须为有限正数")

    dof = len(HUMANOID_DOF_ORDER)
    feature_dim = 2 * dof + 22
    slices = make_feature_slices(dof)
    lin_s, lin_e = slices["root_linear_velocity_body"]
    ang_s, ang_e = slices["root_angular_velocity_body"]

    folder = HJN_LAB_ASSETS_DIR / "motions/humanoid_amp/processed"
    parts = [args.part] if args.part else [1, 2]
    clips = [(part, load_checked_clip(folder / f"part{part}.npz")) for part in parts]
    cfg = SimulationCfg(dt=1 / 30, physics=SimplePhysicsCfg().default)
    reports = []

    with launch_simulation(cfg, {"visualizer": "none"}):
        sim = SimulationContext(cfg)
        scene = instantiate(HumanoidAmpCheckSceneCfg(num_envs=4, env_spacing=2.5))
        sim.reset()
        robot = scene["robot"]
        observer = HumanoidAmpObservation(robot)
        device = robot.device
        yaws = np.array([0.0, 0.7, -1.3, 2.8])
        yaw_rotations = Rotation.from_rotvec(np.column_stack((np.zeros(4), np.zeros(4), yaws)))
        origins = scene.env_origins.cpu().numpy()
        floor_world = scene.env_origins[:, 2]
        try:
            for part, clip in clips:
                count = min(len(clip["features"]), args.max_frames or len(clip["features"]))
                maxima = np.zeros(feature_dim)
                worst_frame = 0
                worst_error = 0.0
                for i in range(count):
                    root_rotation = yaw_rotations * Rotation.from_quat(clip["root_quaternions_xyzw"][i])
                    positions = yaw_rotations.apply(np.tile(clip["root_positions"][i], (4, 1))) + origins
                    positions[:, 2] -= float(clip["floor_world_z"])
                    pose = np.column_stack((positions, root_rotation.as_quat()))
                    expected = clip["features"][i]
                    velocity = np.column_stack(
                        (
                            root_rotation.apply(np.tile(expected[lin_s:lin_e], (4, 1))),
                            root_rotation.apply(np.tile(expected[ang_s:ang_e], (4, 1))),
                        )
                    )

                    def as_tensor(array):
                        return torch.as_tensor(array, dtype=torch.float32, device=device)

                    robot.write_root_pose_to_sim_index(root_pose=as_tensor(pose))
                    robot.write_joint_position_to_sim_index(
                        position=as_tensor(np.tile(clip["joint_positions"][i], (4, 1))), joint_ids=observer.joint_ids
                    )
                    robot.write_joint_velocity_to_sim_index(
                        velocity=as_tensor(np.tile(clip["joint_velocities"][i], (4, 1))), joint_ids=observer.joint_ids
                    )
                    robot.write_root_link_velocity_to_sim_index(root_velocity=as_tensor(velocity))
                    sim.forward()
                    scene.update(cfg.dt)
                    observed = observer(floor_world_z=floor_world)
                    if observed.shape != (4, feature_dim) or not torch.isfinite(observed).all():
                        raise ValueError("仿真端AMP观测形状错误或包含非有限数值")
                    difference = np.abs(observed.cpu().numpy() - expected)
                    maxima = np.maximum(maxima, difference.max(axis=0))
                    if difference.max() > worst_error:
                        worst_error, worst_frame = float(difference.max()), i

                group_max = {name: float(maxima[start:end].max()) for name, (start, end) in slices.items()}
                reports.append(
                    {
                        "part": part,
                        "checked_frames": count,
                        "max_abs_error": float(maxima.max()),
                        "worst_frame": worst_frame,
                        "group_max_abs_error": group_max,
                        "passed": bool(maxima.max() <= args.tolerance),
                    }
                )
                print(
                    f"part{part}: 核对{count}帧×4环境，最大绝对误差 {maxima.max():.6f} "
                    f"(最差帧 {worst_frame}, 阈值 {args.tolerance})"
                )
        finally:
            sim.stop()
            sim.clear_instance()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n")
    if not all(r["passed"] for r in reports):
        raise SystemExit("Humanoid AMP 观测核对超出允许误差阈值")
    print(f"PASS: 76维 Humanoid AMP GPU 观测与参考特征全部对齐，报告已写入 {args.output}")


if __name__ == "__main__":
    main()
