"""用独立SciPy坐标变换核对Torch观测，而非重复Torch实现。"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hjn_lab.amp.observations import compute_amp_features, inverse_rotate_xyzw, rotate_xyzw
from hjn_lab.amp.reference import make_features


def test_quaternion_rotation_broadcast_and_inverse():
    rotations = Rotation.from_euler("XYZ", [[0.3, -0.2, 1.0], [-0.6, 0.5, -1.3]])
    vectors = np.arange(24).reshape(2, 4, 3) / 10
    q = torch.tensor(rotations.as_quat(), dtype=torch.float32)[:, None, :]
    actual = rotate_xyzw(q, torch.tensor(vectors, dtype=torch.float32))
    expected = np.stack([r.apply(v) for r, v in zip(rotations, vectors, strict=True)])
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6)
    np.testing.assert_allclose(inverse_rotate_xyzw(q, actual).numpy(), vectors, atol=1e-6)


def test_full_observation_matches_independent_numpy_reference():
    rng = np.random.default_rng(42)
    n = 3
    root_rotation = Rotation.random(n, random_state=rng)
    local_rotation = Rotation.random(n * 4, random_state=rng)
    root = rng.normal(size=(n, 3))
    local_bodies = rng.normal(size=(n, 4, 3))
    offsets = rng.normal(size=(4, 3)) / 10
    body_world = np.stack([r.apply(p) for r, p in zip(root_rotation, local_bodies, strict=True)]) + root[:, None, :]
    root_repeated = Rotation.from_quat(np.repeat(root_rotation.as_quat(), 4, axis=0))
    body_quaternions = (root_repeated * local_rotation).as_quat().reshape(n, 4, 4)
    local_points = local_bodies + local_rotation.apply(np.tile(offsets, (n, 1))).reshape(n, 4, 3)
    linear, angular = rng.normal(size=(2, n, 3))
    joints, dq = rng.normal(size=(2, n, 23))
    floor = np.array([-0.2, 0.1, 1.5])
    expected = make_features(
        joints,
        dq,
        local_points[:, :2],
        local_points[:, 2:],
        linear,
        angular,
        root_rotation.inv().apply(np.tile([0, 0, -1], (n, 1))),
        root[:, 2] - floor,
    )

    def tensor(array):
        return torch.tensor(array, dtype=torch.float32)

    observed = compute_amp_features(
        tensor(joints),
        tensor(dq),
        tensor(root),
        tensor(root_rotation.as_quat()),
        tensor(root_rotation.apply(linear)),
        tensor(root_rotation.apply(angular)),
        tensor(body_world),
        tensor(body_quaternions),
        tensor(offsets),
        tensor(floor),
    )
    assert observed.shape == (n, 68)
    assert observed.dtype == torch.float32
    np.testing.assert_allclose(observed.numpy(), expected, atol=2e-6)
