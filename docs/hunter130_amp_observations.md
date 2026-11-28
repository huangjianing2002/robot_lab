# Hunter130 AMP：第二步，参考特征与实际模型观测对齐

本阶段继续独立实现，没有复制厂家观测或训练代码。新增 `src/hjn_lab/amp/observations.py`，从当前Newton机器人状态计算与第一步完全同序的68维AMP观测。现有PPO任务没有自动添加这些观测，尚未开始AMP训练。

## 文件与运行

- `src/hjn_lab/amp/observations.py`：批量Torch计算、关节/连杆名字映射、预留环境观测函数。
- `scripts/check_hunter130_amp_observations.py`：真实GPU模型的逐帧核对。
- `tests/test_amp_observations.py`：用独立NumPy/SciPy计算核对Torch坐标转换。
- `logs/amp_checks/observation_report.json`：本次实际模型核对报告，logs默认不上传GitHub。

```bash
cd /home/huangjianing/robot_lab_clone
env -u PYTHONPATH .venv/bin/python scripts/check_hunter130_amp_observations.py
```

不打开窗口，默认核对两段全部帧。快速检查可以增加 `--max-frames 10 --output /tmp/amp_observation_report.json`。可用 `--part 1` 只检查第一段。需要先运行第一步生成参考NPZ。

## 实际计算的流程

1. 按 `HUNTER130_DOF_ORDER` 查找真实关节编号，读取23个绝对关节角及速度。
2. 缓存左右脚和左右肘的连杆编号。脚底中心来自当前USD几何包围盒；前臂局部端点与参考端共用同一常量。
3. 将局部参考点通过对应连杆姿态转入世界坐标，再转换到根连杆pelvis的局部坐标。
4. 将根连杆原点的世界线速度、角速度转换到根局部坐标。根原点与质心线速度不能混用：机器人有角速度时，两点速度一般不同。
5. 计算重力方向和根离地高度，拼成68维。这里不使用策略的历史观测、噪声或默认角度偏移。

初始化时读取一次模型；每步使用GPU张量计算，不在每步调用CPU运动学或读取参考文件。当前仅验证Newton的xyzw四元数和ProxyArray接口；其他物理后端需要单独适配。

手动使用时：

```python
from hjn_lab.amp.observations import Hunter130AmpObservation

# robot是已初始化的Hunter130仿真对象；构造器只创建一次。
observer = Hunter130AmpObservation(robot)
features = observer(floor_world_z=0.0)  # (num_envs, 68)
```

也预留了 `hunter130_amp_observation(env)`，供后续独立AMP任务配置使用。它在环境内缓存观测对象；平地地面高度使用每个环境原点的Z。不能直接用于起伏地形而不定义相应地面高度。

## 怎样证明两端一致

核对脚本将每个参考状态写入实际机器人，包括根位姿、根连杆速度、关节角和关节速度，再执行正向运动学并读取新的AMP观测。没有积分动力学，因此不会被重力或接触带离参考姿态。

同一个参考帧同时放在4个不同环境原点，并施加世界航向0、0.7、-1.3、2.8 rad。局部特征应当相同，借此检查世界/局部坐标及左右顺序是否正确。参考估计地面被平移到实际场景地面，避免高度比较中混入地面原点差异。检查覆盖原始全部帧，包括第一步质量筛查标记的帧；这不代表解除它们的质量标记。

本次完整结果：

| 片段 | 帧数 | 环境数 | 68维最大逐分量绝对误差 |
|---|---:|---:|---:|
| 第一段 | 951 | 4 | 约1.16e-6 |
| 第二段 | 801 | 4 | 约2.28e-6 |

共7008个状态样本通过，阈值2e-4。不同维度单位不同，不能把整行最大误差统一解释为米；脚底、前臂位置误差最大约2.28e-6米，关节角和关节速度读写误差为0。项目19项测试通过。

这验证了姿态写入、状态读取及运动学观测合同，不等同于动态稳定行走或训练成功。

## 下一步

两端特征合同已验证。动作时间采样器、共享归一化和判别器现已独立实现，见 `docs/hunter130_amp_components.md`；后续将与PPO连接。采样器必须尊重质量掩码和片段边界，并匹配仿真控制时间间隔；不能直接把30Hz参考的一帧当作任意控制频率下的一步。
