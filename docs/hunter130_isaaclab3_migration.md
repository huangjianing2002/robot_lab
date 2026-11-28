# Hunter130 23 自由度：Isaac Lab 3.0 接口转换

参考厂家 hunter130_train 固定提交 `c80db6934dabd2dcb2699dde915a42587d291842` 的 `legged_lab/assets/hunter130/hunter130.py`。
原始配置、URDF 和所引用 mesh 随新资产保存，可检查 `src/hjn_lab/assets/data/models/hunter130_23dof/source    /`。
模型本身只有 23 个活动关节，没有手腕关节；不是从 25 自由度模型里只删除两个执行器。

## 执行器参数

旧版：

```python
ImplicitActuatorCfg(
    joint_names_expr=[".*_hip_pitch_joint"],
    effort_limit_sim=150.0,
    velocity_limit_sim=25.0,
    stiffness=300.0,
    damping=15.0,
)
```

当前版本：

```python
ImplicitActuatorCfg(
    joint_names_expr=[".*_hip_pitch_joint"],
    joint_effort_limit=150.0,
    joint_velocity_limit=25.0,
    stiffness=300.0,
    damping=15.0,
)
```

`velocity_limit_sim` 对应 `joint_velocity_limit`（求解器速度限制），不是 `actuator_velocity_limit`（执行器模型速度参数）。是否严格执行速度限制取决于后端。
厂家仿真设置为所有关节 25 rad/s，本次原样保留；这不是硬件额定速度说明。

## 物理属性

`sim_utils.RigidBodyPropertiesCfg` 改为 `isaaclab_physx.sim.schemas.PhysxRigidBodyCfg`。
`sim_utils.ArticulationRootPropertiesCfg` 改为 `PhysxArticulationCfg`，并增加 Newton 的 `NewtonArticulationCfg(self_collision_enabled=False)`。
PhysX 的位置/速度求解迭代参数保留 8/4；它们不代表 Newton 求解器中具有同样的含义。

## 模型导入和加载

厂家用 `UrdfFileCfg` 在启动时转换；本项目先转换，再通过 `UsdFileCfg` 加载打包的 USD。
旧导入参数 `collider_type="convex_hull"` 对应新转换参数 `collision_type="Convex Hull"`。
转换保留 `fix_base=False`、`merge_fixed_joints=True`，导入时 PD gains 使用 `None`，运行时由执行器配置施加厂家 PD 参数。
初始高度 0.7 m、23 个关节的初始位置、软限位系数 0.9 和四组执行器参数均逐项保留。

重新转换和检查：

```bash
uv run --extra importers python scripts/tools/convert_hunter130.py
env -u PYTHONPATH uv run --extra importers pytest -q
env -u PYTHONPATH uv run --extra importers python scripts/check_hunter130.py
```

最后一条执行单机器人 100 步 GPU 资产/控制检查，不训练策略，也不能证明机器人已学会平衡或行走。
G1 任务保留；Hunter130 已接入专属环境、奖励与 PPO，任务 ID 为 `HJN-Velocity-Hunter130`。
