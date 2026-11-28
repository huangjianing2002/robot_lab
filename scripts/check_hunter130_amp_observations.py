"""第二步：把参考状态写入实际Newton模型，核对独立实现的68维AMP观测。

多环境使用不同世界平移和航向，验证根局部特征不随世界坐标变化。
只做正向运动学，不训练、不积分动力学；检查包括被质量掩码标记的原始帧。
"""

import argparse
import hashlib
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

from hjn_lab.amp.observations import Hunter130AmpObservation
from hjn_lab.amp.reference import FEATURE_SLICES, SCHEMA_VERSION
from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.hunter130 import HUNTER130_CFG, HUNTER130_DOF_ORDER
from hjn_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg


@configclass
class AmpCheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    robot = HUNTER130_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def load_checked_clip(path):
    with np.load(path, allow_pickle=False) as data:
        clip = {k: data[k].copy() for k in data.files}
    if str(clip["schema_version"]) != SCHEMA_VERSION or tuple(clip["joint_names"].tolist()) != HUNTER130_DOF_ORDER:
        raise ValueError("特征版本或关节顺序不一致，请重新生成参考数据")
    n = len(clip["features"])
    expected_shapes = {
        "features": (n, 68),
        "joint_positions": (n, 23),
        "joint_velocities": (n, 23),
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
    parser.add_argument("--output", type=Path, default=Path("logs/amp_checks/observation_report.json"))
    parser.add_argument("--tolerance", type=float, default=2e-4, help="逐分量绝对误差阈值")
    args = parser.parse_args()
    if args.max_frames < 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("max-frames须非负，tolerance须为有限正数")
    folder = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp/processed"
    parts = [args.part] if args.part else [1, 2]
    clips = [(part, load_checked_clip(folder / f"part{part}.npz")) for part in parts]
    cfg = SimulationCfg(dt=1 / 30, physics=SimplePhysicsCfg().default)
    reports = []
    with launch_simulation(cfg, {"visualizer": "none"}):
        sim = SimulationContext(cfg)
        scene = instantiate(AmpCheckSceneCfg(num_envs=4, env_spacing=2.5))
        sim.reset()
        robot = scene["robot"]
        observer = Hunter130AmpObservation(robot)
        device = robot.device
        # 四个环境同一姿态分别绕世界竖直轴旋转，环境原点也不同。
        yaws = np.array([0.0, 0.7, -1.3, 2.8])
        yaw_rotations = Rotation.from_rotvec(np.column_stack((np.zeros(4), np.zeros(4), yaws)))
        origins = scene.env_origins.cpu().numpy()
        floor_world = scene.env_origins[:, 2]
        try:
            for part, clip in clips:
                count = min(len(clip["features"]), args.max_frames or len(clip["features"]))
                maxima = np.zeros(68)
                worst_frame = 0
                worst_error = 0.0
                for i in range(count):
                    root_rotation = yaw_rotations * Rotation.from_quat(clip["root_quaternions_xyzw"][i])
                    positions = yaw_rotations.apply(np.tile(clip["root_positions"][i], (4, 1))) + origins
                    # 参考原点与估计地面不一定重合；把参考地面平移到仿真地面。
                    positions[:, 2] -= float(clip["floor_world_z"])
                    pose = np.column_stack((positions, root_rotation.as_quat()))
                    expected = clip["features"][i]
                    # 明确写根连杆原点速度；质心速度因角速度叉乘偏移而不同。
                    velocity = np.column_stack(
                        (
                            root_rotation.apply(np.tile(expected[58:61], (4, 1))),
                            root_rotation.apply(np.tile(expected[61:64], (4, 1))),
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
                    if observed.shape != (4, 68) or not torch.isfinite(observed).all():
                        raise ValueError("仿真端AMP观测形状错误或包含非有限数值")
                    difference = np.abs(observed.cpu().numpy() - expected)
                    maxima = np.maximum(maxima, difference.max(axis=0))
                    if difference.max() > worst_error:
                        worst_error, worst_frame = float(difference.max()), i
                    if i % 250 == 0 or i == count - 1:
                        print(f"part{part} {i + 1}/{count}，累计最大误差 {maxima.max():.8g}", flush=True)
                reports.append(
                    {
                        "part": part,
                        "checked_frames": count,
                        "environments": 4,
                        "source_npz_sha256": hashlib.sha256((folder / f"part{part}.npz").read_bytes()).hexdigest(),
                        "max_abs_error": float(maxima.max()),
                        "worst_frame": worst_frame,
                        "error_by_feature": {
                            name: float(maxima[start:end].max()) for name, (start, end) in FEATURE_SLICES.items()
                        },
                        "passed": bool(maxima.max() <= args.tolerance),
                    }
                )
        finally:
            sim.stop()
            sim.clear_instance()
    report = {
        "schema_version": SCHEMA_VERSION,
        "backend": "newton",
        "quaternion_order": "xyzw",
        "tolerance": args.tolerance,
        "world_yaw_angles_rad": yaws.tolist(),
        "clips": reports,
        "passed": all(r["passed"] for r in reports),
        "scope": "state write/read and kinematic feature agreement; not dynamics or trained policy",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit("AMP参考与仿真观测不一致，禁止直接接入训练")


if __name__ == "__main__":
    main()
