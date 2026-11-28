"""Check posture rewards against known rotations and isolated action channels."""

from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from hjn_lab.tasks.locomotion.mdp.rewards import body_upright_l2, selected_action_l1


def test_chest_tilt_penalty_is_heading_invariant_and_reads_chest():
    # Two vertical chests with different headings; two tilted chests about different axes.
    roll = torch.tensor([0.0, 0.0, torch.pi / 6, 0.0])
    pitch = torch.tensor([0.0, 0.0, 0.0, -torch.pi / 6])
    yaw = torch.tensor([0.0, 1.4, 0.7, -0.8])
    chest = quat_from_euler_xyz(roll, pitch, yaw)
    pelvis = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.zeros(4))
    bodies = torch.stack((pelvis, chest), dim=1)
    robot = SimpleNamespace(data=SimpleNamespace(body_quat_w=SimpleNamespace(torch=bodies)))
    env = SimpleNamespace(scene={"robot": robot})
    cfg = SceneEntityCfg("robot", body_ids=[1])
    value = body_upright_l2(env, cfg)
    torch.testing.assert_close(value, torch.tensor([0.0, 0.0, 0.25, 0.25]), atol=1e-6, rtol=1e-5)


def test_selected_action_penalty_ignores_other_joint_actions():
    actions = torch.ones(2, 23) * 0.9
    actions[0, [2, 8]] = 0.0
    actions[1, 2] = -0.2
    actions[1, 8] = 0.3
    term = SimpleNamespace(raw_actions=actions)
    manager = SimpleNamespace(get_term=lambda name: term if name == "joint_position" else None)
    env = SimpleNamespace(action_manager=manager)
    torch.testing.assert_close(
        selected_action_l1(env, "joint_position", [2, 8]), torch.tensor([0.0, 0.5])
    )


def test_feet_width_penalty_ignores_heading_and_detects_crossed_feet():
    from hjn_lab.tasks.locomotion.mdp.rewards import feet_width_l1

    feet = torch.tensor([
        [[0.0, 0.13, 0.0], [0.0, -0.13, 0.0]],
        [[-0.13, 0.0, 0.0], [0.13, 0.0, 0.0]],
        [[0.0, 0.30, 0.0], [0.0, -0.30, 0.0]],
        [[0.0, -0.13, 0.0], [0.0, 0.13, 0.0]],
    ])
    q = quat_from_euler_xyz(torch.zeros(4), torch.zeros(4), torch.tensor([0.0, torch.pi / 2, 0.0, 0.0]))
    robot = SimpleNamespace(data=SimpleNamespace(
        body_pos_w=SimpleNamespace(torch=feet), root_quat_w=SimpleNamespace(torch=q)
    ))
    env = SimpleNamespace(scene={"robot": robot})
    value = feet_width_l1(env, SceneEntityCfg("robot", body_ids=[0, 1]))
    torch.testing.assert_close(value, torch.tensor([0.0, 0.0, 0.30, 0.48]), atol=1e-6, rtol=1e-5)


def test_clearance_rewards_only_swing_foot_and_is_disabled_for_standing():
    from hjn_lab.tasks.locomotion.mdp.rewards import swing_foot_clearance

    feet = torch.zeros(3, 2, 3)
    feet[0, 0, 2] = 0.08  # Left foot at the desired swing height.
    feet[1, 1, 2] = 0.08  # Right foot raised during its support phase.
    feet[2, 0, 2] = 0.08  # Correct height, but a standing command.
    commands = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=SimpleNamespace(torch=feet)))
    env = SimpleNamespace(
        scene={"robot": robot}, device="cpu", step_dt=0.02,
        episode_length_buf=torch.tensor([30, 30, 30]),
        command_manager=SimpleNamespace(get_command=lambda name: commands),
    )
    value = swing_foot_clearance(
        env, SceneEntityCfg("robot", body_ids=[0, 1]), "base_velocity",
        period=0.8, offset=[0.0, 0.5], stance_ratio=0.6,
    )
    assert value[0] > 0.49
    assert value[1] < 0.01
    assert value[2] == 0.0
