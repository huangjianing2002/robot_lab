"""验证 USD 关节局部坐标、旋转轴和非零子坐标偏移的运动学转换。"""

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from hjn_lab.assets.robots.g1 import G1_DOF_ORDER, G1_USD_PATH
from hjn_lab.assets.robots.hunter130 import HUNTER130_DOF_ORDER, HUNTER130_USD_PATH
from hjn_lab.utils.retargeting import UsdKinematics


def test_rotated_joint_axis_and_child_anchor(tmp_path):
    path = tmp_path / "one_hinge.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Robot")
    UsdGeom.Xform.Define(stage, "/Robot/root")
    UsdGeom.Xform.Define(stage, "/Robot/child")
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/hinge")
    joint.CreateBody0Rel().SetTargets(["/Robot/root"])
    joint.CreateBody1Rel().SetTargets(["/Robot/child"])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 1))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(np.sqrt(0.5), Gf.Vec3f(0, 0, np.sqrt(0.5))))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0.2))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1))
    joint.CreateAxisAttr().Set("Y")
    joint.CreateLowerLimitAttr().Set(-180)
    joint.CreateUpperLimitAttr().Set(180)
    stage.GetRootLayer().Save()
    model = UsdKinematics(path, ["hinge"])
    model.forward([np.pi / 2])
    # 父坐标先绕Z转90度，关节再绕其Y轴转90度，最后减去子坐标中的锚点偏移。
    np.testing.assert_allclose(model.position("child"), [0.0, -0.2, 1.0], atol=1e-7)
    expected_rotation = Rotation.from_euler("z", np.pi / 2) * Rotation.from_euler("y", np.pi / 2)
    np.testing.assert_allclose(model.rotation("child"), expected_rotation.as_matrix(), atol=1e-7)


def test_real_models_match_independent_usd_zero_pose():
    for path, names in [(G1_USD_PATH, G1_DOF_ORDER), (HUNTER130_USD_PATH, HUNTER130_DOF_ORDER)]:
        model = UsdKinematics(path, names)
        assert model.validate_zero_pose() < 5e-4
        assert np.all(model.limits[:, 0] < model.limits[:, 1])


def test_hunter_forearm_reference_follows_actual_model():
    # 厂家23自由度URDF肘坐标已绕Y转90度，局部+X在零位指向下方。
    # 不能使用另一坐标约定下的局部-Z，否则虚拟手端会指向后方。
    import runpy
    from pathlib import Path

    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/retarget_hunter130_to_g1.py"))
    model = UsdKinematics(HUNTER130_USD_PATH, HUNTER130_DOF_ORDER)
    model.forward(np.zeros(23))
    offset = script["SOURCE_HAND_OFFSET"]
    for side in ("left", "right"):
        link = f"{side}_elbow_link"
        direction = model.position(link, offset) - model.position(link)
        np.testing.assert_allclose(direction, [0, 0, -0.13015], atol=1e-6)


def test_capsule_distance_includes_end_caps():
    import runpy
    from pathlib import Path

    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/retarget_hunter130_to_g1.py"))
    points = np.array([[0, 0, 0.5], [0.3, 0, 0.5], [0, 0, 1.3], [0, 0, -0.3]])
    distances = script["capsule_clearance"](points, np.zeros(3), np.array([0, 0, 1]), 0.1)
    np.testing.assert_allclose(distances, [-0.1, 0.2, 0.2, 0.2], atol=1e-12)


def test_preview_interpolation_preserves_endpoints_and_short_rotation():
    import runpy
    from pathlib import Path

    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/preview_g1_retarget.py"))
    positions = np.array([[0, 0, 1], [1, 0, 1]], dtype=float)
    joints = np.array([[0.0], [1.0]])
    quats = Rotation.from_euler("z", [[170], [-170]], degrees=True).as_quat()
    p, r, q, dt = script["interpolate_preview"](positions, quats, joints, 1 / 30, 0.5)
    assert len(q) == 5
    assert dt == 1 / 120
    np.testing.assert_allclose(p[[0, -1]], positions)
    np.testing.assert_allclose(q[:, 0], [0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(Rotation.from_quat(r[2]).apply([1, 0, 0]), [-1, 0, 0], atol=1e-12)
