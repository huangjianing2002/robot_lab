"""播放 Hunter130→Humanoid (mini_humanoid 27DOF) 的运动学重定向结果，不运行强化学习或动力学控制器。"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import DomeLightCfg, GroundPlaneCfg, SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate

from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.humanoid import HUMANOID_CFG, HUMANOID_DOF_ORDER, HUMANOID_USD_PATH
from hjn_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg
from hjn_lab.utils.retargeting import UsdKinematics


@configclass
class HumanoidReferenceSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=DomeLightCfg(intensity=750.0))
    robot = HUMANOID_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def interpolate_preview(positions, quats, joints, dt, speed, fps=60):
    """线性插值平移/关节角，球面插值根旋转；保留首尾帧，不跨回环插值。"""
    source_times = np.arange(len(joints)) * dt
    display_times = np.arange(0, source_times[-1], speed / fps)
    display_times = np.r_[display_times, source_times[-1]]
    joints = np.stack([np.interp(display_times, source_times, col) for col in joints.T], axis=1)
    positions = np.stack([np.interp(display_times, source_times, col) for col in positions.T], axis=1)
    quats = Slerp(source_times, Rotation.from_quat(quats))(display_times).as_quat()
    return positions, quats, joints, speed / fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), default=1)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--translate", action="store_true", help="保留平移轨迹，相机跟随机器人。")
    parser.add_argument("--loop", action="store_true", help="重复播放；片段首尾不连续，回环会跳变。")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0 or args.max_frames < 0:
        parser.error("speed须为正数，max-frames须非负")
    if args.headless and args.max_frames == 0:
        parser.error("headless验证须给出正的max-frames")

    path = args.motion or HJN_LAB_ASSETS_DIR / f"motions/humanoid_retarget/part{args.part}.npz"
    with np.load(path, allow_pickle=False) as data:
        names = tuple(data["joint_names"].tolist())
        positions = data["root_positions"].copy()
        quats = data["root_quaternions_xyzw"].copy()
        joints = data["joint_positions"].copy()
        dt = float(data["frame_dt"])
    if names != HUMANOID_DOF_ORDER or joints.shape != (len(positions), len(HUMANOID_DOF_ORDER)):
        raise ValueError("动作的关节顺序/维度与 Humanoid 27DOF 不一致")
    if not np.isfinite(np.concatenate([positions, quats, joints], axis=1)).all():
        raise ValueError("动作含无效数值")
    if not args.translate:
        positions[:, :2] = 0.0

    print(f"Humanoid retargeted reference (part {args.part}): {len(joints)} frames, {dt:.6f} s/frame.")
    print("运动学动画预览，不是已学习的策略；直接写入根部与关节姿态验证轨迹。")

    kinematics = UsdKinematics(HUMANOID_USD_PATH, HUMANOID_DOF_ORDER) if args.headless else None
    check_names = [
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "torso_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_pitch_link",
        "right_wrist_pitch_link",
    ]
    if not args.headless:
        positions, quats, joints, dt = interpolate_preview(positions, quats, joints, dt, args.speed)
        if args.loop:
            print("注意：当前片段不是无缝循环动作，回环会跳变；不加 --loop 时只播放一次。")

    cfg = SimulationCfg(dt=dt, physics=SimplePhysicsCfg().default)
    with launch_simulation(cfg, {"visualizer": "none" if args.headless else "newton_gl"}):
        sim = SimulationContext(cfg)
        scene = instantiate(HumanoidReferenceSceneCfg(num_envs=1, env_spacing=2.5))
        sim.reset()
        robot = scene["robot"]
        ids, found = robot.find_joints(list(names), preserve_order=True)
        assert tuple(found) == names
        body_ids, _ = robot.find_bodies(check_names, preserve_order=True)
        poses = torch.as_tensor(np.concatenate([positions, quats], axis=1), dtype=torch.float32, device=robot.device)
        q = torch.as_tensor(joints, dtype=torch.float32, device=robot.device)
        sim.set_camera_view(eye=(1.8, -1.8, 1.3), target=(0.0, 0.0, 0.6))
        count, max_fk_error = 0, 0.0
        try:
            while sim.is_running() and (args.max_frames == 0 or count < args.max_frames):
                if not args.headless and not args.loop and count >= len(joints):
                    break
                start = time.monotonic()
                index = count % len(joints)
                robot.write_root_pose_to_sim_index(root_pose=poses[index : index + 1])
                robot.write_joint_position_to_sim_index(position=q[index : index + 1], joint_ids=ids)
                sim.forward()
                scene.update(dt)
                if args.headless:
                    torch.testing.assert_close(robot.data.joint_pos.torch[:, ids], q[index : index + 1])
                    assert torch.isfinite(robot.data.body_pos_w.torch).all()
                    kinematics.forward(joints[index])
                    matrix = Rotation.from_quat(quats[index]).as_matrix()
                    expected = (
                        np.array([kinematics.position(name) for name in check_names]) @ matrix.T + positions[index]
                    )
                    actual = robot.data.body_pos_w.torch[0, body_ids].cpu().numpy()
                    error = float(np.max(np.linalg.norm(actual - expected, axis=1)))
                    max_fk_error = max(max_fk_error, error)
                    if error > 0.001:
                        raise ValueError(f"USD playback/FK mismatch: {error} m")
                elif args.translate:
                    x, y = positions[index, :2]
                    sim.set_camera_view(eye=(float(x + 1.8), float(y - 1.8), 1.3), target=(float(x), float(y), 0.6))
                sim.render()
                count += 1
                if not args.headless:
                    time.sleep(max(0.0, dt / args.speed - (time.monotonic() - start)))
        except KeyboardInterrupt:
            pass
        finally:
            print(f"Preview ended: {count} frames; max FK position disagreement={max_fk_error:.8f} m")
            sim.stop()
            sim.clear_instance()


if __name__ == "__main__":
    main()
