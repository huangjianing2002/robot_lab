"""Convert the 27-DOF mini_humanoid URDF into USD without starting Isaac Sim."""

from pathlib import Path

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

from hjn_lab.assets.robots.humanoid import HUMANOID_ASSET_DIR, HUMANOID_URDF_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def _convert(urdf_path: Path, usd_dir: Path) -> str:
    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(usd_dir),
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
    return converter.usd_path


def main():
    pkg_usd = _convert(HUMANOID_URDF_PATH, HUMANOID_ASSET_DIR)
    print(f"Generated package USD file: {pkg_usd}")

    top_urdf = REPO_ROOT / "URDF_mini_humanoid" / "mini_humanoid.urdf"
    if top_urdf.is_file():
        top_usd = _convert(top_urdf, REPO_ROOT / "USD" / "humanoid")
        print(f"Generated top-level USD file: {top_usd}")


if __name__ == "__main__":
    main()
