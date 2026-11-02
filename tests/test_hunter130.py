"""Check manufacturer parity and the converted 23-DOF asset without GPU simulation."""

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Usd, UsdPhysics, UsdUtils

from hjn_lab.assets.robots.hunter130 import (
    HUNTER130_ASSET_DIR,
    HUNTER130_CFG,
    HUNTER130_DOF_ORDER,
    HUNTER130_URDF_PATH,
    HUNTER130_USD_PATH,
)


def _reference_keywords():
    tree = ast.parse((HUNTER130_ASSET_DIR / "source/hunter130_upstream.py.txt").read_text())
    assignment = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HUNTER130_CFG" for t in n.targets)
    )
    return {kw.arg: kw.value for kw in assignment.value.keywords}


def test_vendor_parameters_and_control_coverage():
    ref = _reference_keywords()
    initial = {kw.arg: ast.literal_eval(kw.value) for kw in ref["init_state"].keywords}
    assert HUNTER130_CFG.init_state.pos == initial["pos"]
    assert HUNTER130_CFG.init_state.joint_pos == initial["joint_pos"]
    assert HUNTER130_CFG.init_state.joint_vel == initial["joint_vel"]
    assert HUNTER130_CFG.soft_joint_pos_limit_factor == ast.literal_eval(ref["soft_joint_pos_limit_factor"])
    assert len(HUNTER130_DOF_ORDER) == 23
    assert set(initial["joint_pos"]) == set(HUNTER130_DOF_ORDER)
    coverage = {name: 0 for name in HUNTER130_DOF_ORDER}
    mapping = {"effort_limit_sim": "joint_effort_limit", "velocity_limit_sim": "joint_velocity_limit"}
    for group, node in zip(ref["actuators"].keys, ref["actuators"].values, strict=True):
        cfg = HUNTER130_CFG.actuators[ast.literal_eval(group)]
        for kw in node.keywords:
            assert getattr(cfg, mapping.get(kw.arg, kw.arg)) == ast.literal_eval(kw.value)
        assert cfg.effort_limit_sim is None and cfg.velocity_limit_sim is None
        for name in coverage:
            coverage[name] += int(any(re.fullmatch(p, name) for p in cfg.joint_names_expr))
    assert all(count == 1 for count in coverage.values())


def test_23dof_model_and_source_resources_are_complete():
    robot = ET.parse(HUNTER130_URDF_PATH).getroot()
    joints = {j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"}
    assert joints == set(HUNTER130_DOF_ORDER)
    assert not any("wrist" in name for name in joints)
    for mesh in robot.iter("mesh"):
        path = HUNTER130_URDF_PATH.parent / mesh.get("filename")
        assert path.is_file()
        with path.open("rb") as stream:
            assert not stream.read(64).startswith(b"version https://git-lfs.github.com/spec/")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(HUNTER130_USD_PATH))
    assert not missing
    assert all(Path(layer.realPath).is_relative_to(HUNTER130_ASSET_DIR) for layer in layers)
    assert all(Path(str(asset)).is_relative_to(HUNTER130_ASSET_DIR) for asset in assets)
    stage = Usd.Stage.Open(str(HUNTER130_USD_PATH))
    actual = {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    assert actual == joints
