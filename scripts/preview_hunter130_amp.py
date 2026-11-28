"""播放 Hunter130 厂家的参考动作：直接摆姿态，不进行 PPO/AMP 训练。

学习时可以按这个顺序阅读：
1. load_preview() 读取每帧数据，转换根部姿态表示。
2. main() 创建机器人，并根据关节名字寻找模型中的真实编号。
3. while 循环逐帧设置根部与关节姿态，更新运动学并显示画面。

例如：python scripts/preview_hunter130_amp.py --part 1 --speed 0.5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import DomeLightCfg, GroundPlaneCfg, SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate

from hjn_lab.assets import HJN_LAB_ASSETS_DIR
from hjn_lab.assets.robots.hunter130 import HUNTER130_CFG, HUNTER130_DOF_ORDER
from hjn_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg


@configclass
class ReferenceSceneCfg(InteractiveSceneCfg):
    """预览场景：一个地面、一盏灯，以及已适配好的 23 自由度 Hunter130。"""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=DomeLightCfg(intensity=750.0))
    # replace() 复制配置并调整场景路径，不直接修改 HUNTER130_CFG 本身。
    robot = HUNTER130_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def load_preview(path: Path):
    """读取完整姿态文件，返回原始帧、根部四元数和相邻帧时间间隔。"""

    data = json.loads(path.read_text())
    # 每一行是一帧；float32 与后续 GPU 上的机器人状态数据类型一致。
    frames = np.asarray(data["Frames"], dtype=np.float32)
    dt = float(data["FrameDuration"])
    # 预览文件共 58 列：根部位置3 + 欧拉角3 + 关节角23 + 根部速度6 + 关节速度23。
    # 注意：厂家原始 AMP 特征文件也有58列，但列含义不同，不能只看列数判断格式。
    if frames.ndim != 2 or frames.shape[1] != 58 or not np.isfinite(frames).all():
        raise ValueError("Expected finite 58-column complete visualization poses, not raw AMP features.")
    # DataLayout 是制作预览片段时加入的格式标记；同时检查时间间隔是否有效。
    if not data.get("DataLayout", "").startswith("root_pos_xyz") or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Missing pose layout marker or invalid frame duration.")
    # Python 切片不包含右端点：3:6 取第3、4、5列，编号从0开始。
    # 厂家使用 XYZ 内禀欧拉角，单位为弧度；大写 "XYZ" 不能随意改成小写。
    # SciPy as_quat() 默认输出 xyzw，恰好符合这里 Newton 根部姿态写入接口的顺序。
    xyzw = Rotation.from_euler("XYZ", frames[:, 3:6]).as_quat().astype(np.float32)
    return frames, xyzw, dt


def main():
    # 命令行参数：--part 选择片段，--speed 控制动画速度。
    # --headless 不开窗口；--max-frames 用于有限步数验证，默认0表示循环播放。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2), default=1)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed; 0.5 is half speed.")
    parser.add_argument("--translate", action="store_true", help="Keep root XY motion and follow it with the camera.")
    parser.add_argument("--headless", action="store_true", help="Validate poses without opening a window.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many frames; 0 loops until closed.")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0 or args.max_frames < 0:
        parser.error("speed must be positive and finite; max-frames must be nonnegative")
    if args.headless and args.max_frames == 0:
        parser.error("headless preview requires a positive --max-frames")

    # 这里读取的是匹配好的完整姿态片段，不是直接读取原始 AMP 特征。
    path = HJN_LAB_ASSETS_DIR / "motions/hunter130_amp" / f"preview_part{args.part}.json"
    frames, xyzw, dt = load_preview(path)
    print(f"Reference part {args.part}: {len(frames)} frames, {dt:.6f} s/frame, {len(frames) * dt:.1f} s.")
    print("Reference animation only: direct pose writes, no physical controller and no training.")

    # 使用项目已有的默认 Newton 后端；这里创建场景，但播放时不会积分物理动力学。
    cfg = SimulationCfg(dt=dt, physics=SimplePhysicsCfg().default)
    visualizer = "none" if args.headless else "newton_gl"
    with launch_simulation(cfg, {"visualizer": visualizer}):
        sim = SimulationContext(cfg)
        scene = instantiate(ReferenceSceneCfg(num_envs=1, env_spacing=2.5))
        sim.reset()
        robot = scene["robot"]

        # 关键的关节对齐步骤：按动作文件的关节顺序，查找模型里的真实关节编号。
        # HUNTER130_DOF_ORDER 顺序为：左腿6、右腿6、腰3、左臂4、右臂4。
        # preserve_order=True 保持这份列表的顺序，而不采用 USD 内部的排列顺序。
        # 例如：文件第一个关节是左髋俯仰，即使模型编号为7，也会正确写入编号7。
        joint_ids, names = robot.find_joints(list(HUNTER130_DOF_ORDER), preserve_order=True)
        if tuple(names) != HUNTER130_DOF_ORDER:
            raise ValueError("Robot joint names do not match the reference's 23-DOF order.")

        # 根部完整姿态有7个数：[x, y, z, qx, qy, qz, qw]。
        poses = np.concatenate((frames[:, :3], xyzw), axis=1)
        # 将轨迹起点平移到场景中心；copy() 避免减法过程中修改到作为基准的数组视图。
        poses[:, :2] -= poses[0, :2].copy()
        if not args.translate:
            # 默认固定根部XY，保留高度和朝向，方便原地观察。
            # 这会改变模型与地面的相对运动，因此不能用此画面测量接触滑动。
            poses[:, :2] = 0.0
        # 将多帧数据放到与机器人相同的设备上，通常是GPU。
        pose_tensor = torch.as_tensor(poses, device=robot.device)
        # 6:29 恰好取出23个关节角。这些是绝对角度，不需要乘 action_scale 或加默认姿态。
        joint_tensor = torch.as_tensor(frames[:, 6:29].copy(), device=robot.device)
        sim.set_camera_view(eye=(2.0, -2.0, 1.4), target=(0.0, 0.0, 0.65))
        count = 0
        try:
            while sim.is_running() and (args.max_frames == 0 or count < args.max_frames):
                start = time.monotonic()
                # 取余实现循环播放；循环首尾不一定完全衔接，接缝处可能发生跳变。
                index = count % len(frames)
                # index:index+1 保留批次维度：根部为(1,7)，关节角为(1,23)。
                pose = pose_tensor[index : index + 1]
                joint_pos = joint_tensor[index : index + 1]
                robot.write_root_pose_to_sim_index(root_pose=pose)
                robot.write_joint_position_to_sim_index(position=joint_pos, joint_ids=joint_ids)
                # 正向运动学：根据根部姿态和各关节角，计算所有连杆的位置与朝向。
                # 不调用 sim.step()，所以电机PD、重力和碰撞不会把参考姿态带跑。
                sim.forward()
                scene.update(dt)
                if args.headless:
                    # 无窗口验证：读回状态，确认关节映射、根部写入和连杆坐标有效。
                    torch.testing.assert_close(robot.data.joint_pos.torch[:, joint_ids], joint_pos)
                    torch.testing.assert_close(robot.data.root_link_pose_w.torch, pose)
                    assert torch.isfinite(robot.data.body_pos_w.torch).all()
                elif args.translate:
                    # 保留完整平移轨迹时，相机跟随根部XY移动，避免机器人走出画面。
                    x, y = poses[index, :2]
                    sim.set_camera_view(eye=(float(x + 2), float(y - 2), 1.4), target=(float(x), float(y), 0.65))
                sim.render()
                count += 1
                if not args.headless:
                    # 每帧等待剩余时间；speed=0.5 时，播放时间间隔变成原来的2倍。
                    # 若计算/显示本身已超时，等待0秒；这里不会为了追赶时间跳过动作帧。
                    time.sleep(max(0.0, dt / args.speed - (time.monotonic() - start)))
        except KeyboardInterrupt:
            # Ctrl+C 结束播放，finally 仍会执行清理。
            pass
        finally:
            print(f"Preview ended: {count} frames. No policy was trained or modified.")
            sim.stop()
            sim.clear_instance()


if __name__ == "__main__":
    # 直接运行此文件时才执行 main()；被其他模块导入时不会自动打开窗口。
    main()
