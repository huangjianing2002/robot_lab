# Hunter130 → Humanoid (mini_humanoid) 27 自由度重定向

输入 `../hunter130_amp/preview_part1.json`（951 帧）与 `preview_part2.json`（801 帧），30 Hz，通过有界全身 IK 重定向到 27 自由度的 `humanoid`（`mini_humanoid`）。

## 播放预览命令

```bash
cd /home/huangjianing/robot_lab_clone

# 原地观察步态与摆臂（默认 60Hz 插值单次播放）
env -u PYTHONPATH .venv/bin/python scripts/preview_humanoid_retarget.py --part 1 --speed 1.0
env -u PYTHONPATH .venv/bin/python scripts/preview_humanoid_retarget.py --part 2 --speed 1.0

# 保留世界坐标水平移动并让相机跟随（可加 --loop 循环，--speed 0.5 半速观察细节）
env -u PYTHONPATH .venv/bin/python scripts/preview_humanoid_retarget.py --part 1 --translate --speed 0.5
```

重新生成重定向数据：

```bash
env -u PYTHONPATH .venv/bin/python scripts/retarget_hunter130_to_humanoid.py
```

## 关键几何适配说明

1. **腿长与髋宽缩放**：`humanoid` 零位根到脚底高度约为 `hunter130` 的 `0.910` 倍，但 `hip_pitch → hip_roll` 外壳横向偏移更宽（零位双脚间距比例 `1.137`）。脚部任务目标按腿长 `0.910` 缩放并叠加固有横向偏置，配合支撑段世界坐标锚定与脚底包围盒非穿透约束。
2. **肘部轴线与手腕方向校准**：`humanoid` 的 `elbow_link` 关节原点位于上臂外壳外侧（`±29 mm`），手部连杆 `wrist_pitch_link` 零位局部 `-Z` 朝下；IK 取回肘部轴线中心并以 `wrist_pitch_link` 局部 `[0, 0, -0.05]` 为手掌参考点，限制步行冗余腕部扭转，同时施加前臂/手部对躯干与大腿胶囊体的避碰软约束。
