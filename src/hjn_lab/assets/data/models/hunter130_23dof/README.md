# Hunter130 manufacturer 23-DOF asset

Source: https://github.com/EncosTech/hunter130_train/tree/c80db6934dabd2dcb2699dde915a42587d291842/legged_lab/assets/hunter130
Pinned commit: `c80db6934dabd2dcb2699dde915a42587d291842`.
`source/urdf/hunter130.urdf` and every referenced mesh are exact upstream files.
`source/hunter130_upstream.py.txt` is the reference configuration for the API migration.
The source repository's licensing terms continue to apply to these resources.

Regenerate from the project root with:

```bash
uv run --extra importers python scripts/tools/convert_hunter130.py
```

The converter uses convex hull collisions, an unfixed base, fixed-joint merging,
self-collision disabled, and no PD overrides during import, matching the upstream setup.
PD gains are applied by `HUNTER130_CFG` when spawning the articulation.
The generated entry is `hunter130/hunter130.usda`; retain its complete payloads directory.

This version has 23 revolute joints and no wrist joints. The previous 25-DOF
hardware model is retained at `../hunter130/` and is not used by `HUNTER130_CFG`.
Manufacturer simulation velocity limits are reproduced as 25 rad/s, including
waist joints; these are training settings, not a statement of hardware capability.
Physics backends are different implementations, so equal settings do not imply identical trajectories.
