"""独立实现的GPU端AMP观测，与reference.py中的(2*DOF+22)维合同对应。

这里读取绝对关节角、根连杆速度和连杆坐标，不使用策略的噪声/历史观测。
当前仅针对Newton后端：四元数顺序明确为xyzw，其他后端接入前须单独核对。
"""

import torch

from hjn_lab.amp.reference import FOREARM_OFFSET_LOCAL, HUMANOID_HAND_OFFSET_LOCAL
from hjn_lab.assets.robots.humanoid import HUMANOID_DOF_ORDER, HUMANOID_USD_PATH
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_USD_PATH
from hjn_lab.utils.retargeting import UsdKinematics

POINT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_link", "right_elbow_link")
HUMANOID_POINT_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
)


def rotate_xyzw(quaternion, vector):
    """用单位xyzw四元数旋转向量，支持批量和点维度广播；不调用CPU/SciPy。"""
    xyz = quaternion[..., :3].expand_as(vector)
    twice_cross = 2 * torch.linalg.cross(xyz, vector, dim=-1)
    return vector + quaternion[..., 3:] * twice_cross + torch.linalg.cross(xyz, twice_cross, dim=-1)


def inverse_rotate_xyzw(quaternion, vector):
    inverse = torch.cat((-quaternion[..., :3], quaternion[..., 3:]), dim=-1)
    return rotate_xyzw(inverse, vector)


def compute_amp_features(
    joints,
    joint_velocities,
    root_positions,
    root_quaternions,
    root_linear_world,
    root_angular_world,
    body_positions,
    body_quaternions,
    point_offsets_local,
    floor_world_z,
):
    """纯Torch批量计算：4个点顺序为左脚、右脚、左手/前臂端、右手/前臂端。

    root_linear_world必须是根连杆原点的线速度，不能混用质心线速度。
    位置先从连杆局部转入世界，再减去根位置、转入根局部。
    """
    offsets = point_offsets_local.unsqueeze(0).expand_as(body_positions)
    points_world = body_positions + rotate_xyzw(body_quaternions, offsets)
    points_root = inverse_rotate_xyzw(root_quaternions[:, None, :], points_world - root_positions[:, None, :])
    linear_body = inverse_rotate_xyzw(root_quaternions, root_linear_world)
    angular_body = inverse_rotate_xyzw(root_quaternions, root_angular_world)
    gravity_world = torch.zeros_like(root_positions)
    gravity_world[:, 2] = -1.0
    gravity_body = inverse_rotate_xyzw(root_quaternions, gravity_world)
    floor = torch.as_tensor(floor_world_z, device=joints.device, dtype=joints.dtype)
    height = (root_positions[:, 2] - floor).unsqueeze(-1)
    return torch.cat(
        (joints, joint_velocities, points_root.flatten(1), linear_body, angular_body, gravity_body, height), dim=1
    )


class AmpObservation:
    """初始化一次缓存名字映射与局部参考点，之后每个训练步仅执行GPU张量运算。"""

    def __init__(self, robot, *, dof_order, usd_path, point_body_names, hand_offset_local):
        if not type(robot).__module__.startswith("isaaclab_newton."):
            raise ValueError("该观测适配器只验证了Newton后端的xyzw/ProxyArray接口")
        self.robot = robot
        self.dof_order = tuple(dof_order)
        self.point_body_names = tuple(point_body_names)
        self.joint_ids, names = robot.find_joints(list(self.dof_order), preserve_order=True)
        if tuple(names) != self.dof_order:
            raise ValueError(f"机器人关节名字/顺序与{len(self.dof_order)}自由度定义不一致")
        self.body_ids, names = robot.find_bodies(list(self.point_body_names), preserve_order=True)
        if tuple(names) != self.point_body_names:
            raise ValueError("AMP参考连杆映射不一致")
        model = UsdKinematics(usd_path, self.dof_order)
        offsets = [model.foot_box(name)[0].tolist() for name in self.point_body_names[:2]]
        offsets.extend([list(hand_offset_local), list(hand_offset_local)])
        self.point_offsets = torch.tensor(offsets, dtype=torch.float32, device=robot.device)

    def __call__(self, floor_world_z=0.0):
        """平地的地面世界高度可为标量或每个环境一个值，不从机器人脚高即时估计。"""
        data = self.robot.data
        return compute_amp_features(
            data.joint_pos.torch[:, self.joint_ids],
            data.joint_vel.torch[:, self.joint_ids],
            data.root_link_pos_w.torch,
            data.root_link_quat_w.torch,
            data.root_link_lin_vel_w.torch,
            data.root_link_ang_vel_w.torch,
            data.body_link_pos_w.torch[:, self.body_ids],
            data.body_link_quat_w.torch[:, self.body_ids],
            self.point_offsets,
            floor_world_z,
        )


class Hunter130AmpObservation(AmpObservation):
    """Hunter130 23自由度（68维特征）AMP观测适配器。"""

    def __init__(self, robot):
        super().__init__(
            robot,
            dof_order=HUNTER130_DOF_ORDER,
            usd_path=HUNTER130_USD_PATH,
            point_body_names=POINT_BODY_NAMES,
            hand_offset_local=FOREARM_OFFSET_LOCAL,
        )


class HumanoidAmpObservation(AmpObservation):
    """Humanoid (mini_humanoid) 27自由度（76维特征）AMP观测适配器。"""

    def __init__(self, robot):
        super().__init__(
            robot,
            dof_order=HUMANOID_DOF_ORDER,
            usd_path=HUMANOID_USD_PATH,
            point_body_names=HUMANOID_POINT_BODY_NAMES,
            hand_offset_local=HUMANOID_HAND_OFFSET_LOCAL,
        )


def hunter130_amp_observation(env, asset_name="robot"):
    """预留给独立AMP任务的ObservationTerm；不向现有PPO配置自动添加观测。"""
    cache_name = "_hjn_hunter130_amp_observers"
    if not hasattr(env, cache_name):
        setattr(env, cache_name, {})
    observers = getattr(env, cache_name)
    if asset_name not in observers:
        observers[asset_name] = Hunter130AmpObservation(env.scene[asset_name])
    return observers[asset_name](floor_world_z=env.scene.env_origins[:, 2])


def humanoid_amp_observation(env, asset_name="robot"):
    """Humanoid 27自由度 AMP观测入口。"""
    cache_name = "_hjn_humanoid_amp_observers"
    if not hasattr(env, cache_name):
        setattr(env, cache_name, {})
    observers = getattr(env, cache_name)
    if asset_name not in observers:
        observers[asset_name] = HumanoidAmpObservation(env.scene[asset_name])
    return observers[asset_name](floor_world_z=env.scene.env_origins[:, 2])
