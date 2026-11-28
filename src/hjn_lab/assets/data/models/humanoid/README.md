# Humanoid (mini_humanoid) 27-DOF asset

Source URDF and meshes copied from `URDF_mini_humanoid/` into `source/`.

Regenerate from the project root with:

```bash
env -u PYTHONPATH .venv/bin/python scripts/tools/convert_humanoid.py
```

The converter uses convex hull collisions, an unfixed base, fixed-joint merging,
self-collision disabled, and no PD overrides during import. Runtime PD gains and
effort/velocity limits are applied by `HUMANOID_CFG` in `src/hjn_lab/assets/robots/humanoid.py`.
