# Hunter130 USD asset

Converted locally from `URDF/EC-H130-V2_URDF.urdf` using `scripts/tools/convert_urdf.py`.
URDF source repository: https://github.com/EncosTech/hunter130_hardware
Original resource licensing remains governed by its upstream terms; this conversion does not relicense it.
Source URDF SHA-256: `98444eab04814a292107c37c8b698ac341bc25786b3ff8674f0d33d1799c4614`
Selected conversion output: `USD/hunter130/EC-H130-V2_URDF_3` (latest local conversion at copy time).

Entry point: `EC-H130-V2_URDF.usda`.
Keep the complete `payloads/` directory beside the entry point.
Do not copy only the entry point or change referenced layer names.
The original URDF/mesh and temporary conversion output have not been removed.
The USD contains converted geometry; the raw STL folder is not needed to resolve its layers.

Python asset path:

```python
from hjn_lab.assets.robots.hunter130 import HUNTER130_USD_PATH
usd_path = str(HUNTER130_USD_PATH)
```

This registers an asset path only. No Hunter130 articulation configuration or RL task has been added yet.
Joint drives, collision geometry, initial pose and actuator settings still require validation before training.
