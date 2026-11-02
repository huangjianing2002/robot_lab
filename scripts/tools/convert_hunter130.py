"""Convert the pinned manufacturer 23-DOF Hunter130 without starting Isaac Sim."""

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

from hjn_lab.assets.robots.hunter130 import HUNTER130_ASSET_DIR, HUNTER130_URDF_PATH


def main():
    cfg = UrdfConverterCfg(
        asset_path=str(HUNTER130_URDF_PATH),
        usd_dir=str(HUNTER130_ASSET_DIR),
        fix_base=False,
        merge_fixed_joints=True,
        collision_type="Convex Hull",
        self_collision=False,
        force_usd_conversion=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
        ),
    )
    converter = UrdfConverter(cfg)
    print(f"Generated USD file: {converter.usd_path}")


if __name__ == "__main__":
    main()
