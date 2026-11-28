"""从 USD 关节坐标建立仅用于正向/逆向运动学的 MuJoCo 模型。

不使用这里的人造质量进行动力学训练；真正的预览仍加载原 USD。
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def usd_quat_xyzw(quat):
    return np.array([*quat.GetImaginary(), quat.GetReal()], dtype=float)


def vector_string(values):
    return " ".join(f"{float(x):.12g}" for x in values)


class UsdKinematics:
    """以名字显式指定关节顺序，保留 USD 的关节轴、两个局部坐标及限位。"""

    def __init__(self, path, joint_names):
        self.stage = Usd.Stage.Open(str(path))
        if self.stage is None:
            raise ValueError(f"Cannot open {path}")
        units = UsdGeom.GetStageMetersPerUnit(self.stage)
        if not np.isclose(units, 1.0):
            raise ValueError("This demo requires metre-based USD assets.")
        self.joint_names = tuple(joint_names)
        joints = []
        bodies = {}
        children = set()
        for prim in self.stage.Traverse():
            if not (prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.FixedJoint)):
                continue
            joint = UsdPhysics.Joint(prim)
            parents, targets = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if len(parents) != 1 or len(targets) != 1:
                raise ValueError(f"Expected an internal tree joint: {prim.GetPath()}")
            parent, child = str(parents[0]), str(targets[0])
            bodies[parent] = self.stage.GetPrimAtPath(parents[0])
            bodies[child] = self.stage.GetPrimAtPath(targets[0])
            if child in children:
                raise ValueError("Closed kinematic loops are not supported by this demo.")
            children.add(child)
            joints.append((prim, joint, parent, child))
        roots = set(bodies) - children
        if len(roots) != 1:
            raise ValueError(f"Expected one root, got {roots}")
        self.root_path = roots.pop()
        self.body_paths = {prim.GetName(): path for path, prim in bodies.items()}
        if len(self.body_paths) != len(bodies):
            raise ValueError("Body names must be unique.")
        xml = ET.Element("mujoco", model="usd_kinematics_only")
        ET.SubElement(xml, "compiler", angle="radian", fusestatic="false")
        ET.SubElement(xml, "option", gravity="0 0 0")
        world = ET.SubElement(xml, "worldbody")
        root = ET.SubElement(world, "body", name=bodies[self.root_path].GetName())
        elements = {self.root_path: root}
        remaining = list(joints)
        while remaining:
            progressed = False
            for entry in remaining[:]:
                prim, joint, parent, child = entry
                if parent not in elements:
                    continue
                q0 = usd_quat_xyzw(joint.GetLocalRot0Attr().Get())
                q1 = usd_quat_xyzw(joint.GetLocalRot1Attr().Get())
                frame = ET.SubElement(
                    elements[parent],
                    "body",
                    name=f"joint_frame__{prim.GetName()}",
                    pos=vector_string(joint.GetLocalPos0Attr().Get()),
                    quat=vector_string(q0[[3, 0, 1, 2]]),
                )
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    hinge = UsdPhysics.RevoluteJoint(prim)
                    axis = np.eye(3)["XYZ".index(hinge.GetAxisAttr().Get())]
                    limits = np.deg2rad([hinge.GetLowerLimitAttr().Get(), hinge.GetUpperLimitAttr().Get()])
                    ET.SubElement(
                        frame,
                        "joint",
                        name=prim.GetName(),
                        type="hinge",
                        axis=vector_string(axis),
                        limited="true",
                        range=vector_string(limits),
                    )
                    # 只满足 MuJoCo 模型编译要求；本工具不会推进动力学。
                    ET.SubElement(frame, "inertial", pos="0 0 0", mass="1", diaginertia="0.01 0.01 0.01")
                r1_inv = Rotation.from_quat(q1).inv()
                elements[child] = ET.SubElement(
                    frame,
                    "body",
                    name=bodies[child].GetName(),
                    pos=vector_string(-r1_inv.apply(joint.GetLocalPos1Attr().Get())),
                    quat=vector_string(r1_inv.as_quat()[[3, 0, 1, 2]]),
                )
                remaining.remove(entry)
                progressed = True
            if not progressed:
                raise ValueError("Disconnected or cyclic joint tree.")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        if self.model.nq != len(joint_names):
            raise ValueError("Unexpected model DOF count.")
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        if min(ids) < 0:
            raise ValueError("Joint name mapping failed.")
        self.qpos_ids = self.model.jnt_qposadr[ids]
        self.limits = self.model.jnt_range[ids].copy()
        self.body_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.body_paths
        }

    def forward(self, q):
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)

    def position(self, name, offset=None):
        index = self.body_ids[name]
        result = self.data.xpos[index].copy()
        if offset is not None:
            result += self.data.xmat[index].reshape(3, 3) @ np.asarray(offset)
        return result

    def rotation(self, name):
        return self.data.xmat[self.body_ids[name]].reshape(3, 3).copy()

    def foot_box(self, name):
        prim = self.stage.GetPrimAtPath(self.body_paths[name])
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        bounds = cache.ComputeRelativeBound(prim, prim).ComputeAlignedBox()
        low, high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
        center = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
        corners = np.array([[x, y, low[2]] for x in [low[0], high[0]] for y in [low[1], high[1]]])
        return center, corners

    def validate_zero_pose(self):
        """独立核对：USD 自带的静态零位连杆坐标，必须和生成的运动学模型一致。"""
        self.forward(np.zeros(len(self.joint_names)))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        root = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.root_path))).T
        inverse = np.linalg.inv(root)
        maximum = 0.0
        for name, path in self.body_paths.items():
            transform = inverse @ np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))).T
            error = np.linalg.norm(transform[:3, 3] - self.position(name))
            rotation_error = np.linalg.norm(transform[:3, :3] - self.rotation(name))
            maximum = max(maximum, error, rotation_error)
        if maximum > 5e-4:
            raise ValueError(f"USD/MuJoCo zero-pose mismatch: {maximum}")
        return maximum
