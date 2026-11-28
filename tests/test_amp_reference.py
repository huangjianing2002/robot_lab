"""参考特征的坐标和时间约定测试，不启动仿真器。"""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hjn_lab.amp.reference import FEATURE_SLICES, differentiate_poses, load_pose_clip, make_features


def test_derivatives_follow_body_frame_and_handle_angle_wrap():
    dt = 0.1
    t = np.arange(5) * dt
    # 跨越欧拉角正负180度时，实际仍以恒定角速度旋转。
    rotations = Rotation.from_euler("z", np.array([[178], [179], [180], [-179], [-178]]), degrees=True)
    positions = t[:, None] * np.array([1, 2, 0])
    joints = np.repeat((t**2)[:, None], 23, axis=1)
    linear, angular, dq = differentiate_poses(positions, rotations, joints, dt)
    np.testing.assert_allclose(linear, rotations.inv().apply(np.tile([1, 2, 0], (5, 1))), atol=1e-12)
    np.testing.assert_allclose(angular, np.tile([0, 0, np.deg2rad(10)], (5, 1)), atol=1e-12)
    np.testing.assert_allclose(dq, np.repeat((2 * t)[:, None], 23, axis=1), atol=1e-12)
    # 改变世界朝向，不应改变根局部的速度特征。
    yaw = Rotation.from_euler("z", 0.7)
    rotated_linear, rotated_angular, _ = differentiate_poses(yaw.apply(positions), yaw * rotations, joints, dt)
    np.testing.assert_allclose(rotated_linear, linear, atol=1e-12)
    np.testing.assert_allclose(rotated_angular, angular, atol=1e-12)


def test_feature_schema_keeps_left_right_and_field_order():
    expected = np.arange(68, dtype=np.float32)[None, :]
    features = make_features(
        expected[:, :23],
        expected[:, 23:46],
        expected[:, 46:52].reshape(1, 2, 3),
        expected[:, 52:58].reshape(1, 2, 3),
        expected[:, 58:61],
        expected[:, 61:64],
        expected[:, 64:67],
        expected[:, 67],
    )
    np.testing.assert_array_equal(features, expected)
    assert features.dtype == np.float32
    assert list(FEATURE_SLICES.values()) == [
        [0, 23],
        [23, 46],
        [46, 52],
        [52, 58],
        [58, 61],
        [61, 64],
        [64, 67],
        [67, 68],
    ]
    with pytest.raises(ValueError, match="有限数值"):
        make_features(
            expected[:, :23] * np.nan,
            expected[:, 23:46],
            expected[:, 46:52].reshape(1, 2, 3),
            expected[:, 52:58].reshape(1, 2, 3),
            expected[:, 58:61],
            expected[:, 61:64],
            expected[:, 64:67],
            expected[:, 67],
        )


def test_pose_loader_rejects_ambiguous_features_and_invalid_timing(tmp_path):
    path = tmp_path / "motion.json"
    data = {"Frames": np.zeros((3, 58)).tolist(), "FrameDuration": 1 / 30}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="格式标记"):
        load_pose_clip(path)
    data["DataLayout"] = (
        "root_pos_xyz(3), root_intrinsic_XYZ_euler_rad(3), L_leg(6), R_leg(6), waist(3), L_arm(4), R_arm(4)"
    )
    data["FrameDuration"] = -1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="帧间隔"):
        load_pose_clip(path)
    data["FrameDuration"] = 1 / 30
    path.write_text(json.dumps(data))
    _, frames, dt = load_pose_clip(path)
    assert frames.shape == (3, 58)
    assert dt == 1 / 30
