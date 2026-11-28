# Hunter130 AMP V2 策略导出与验证

源模型：`logs/rsl_rl/hunter130_amp_v2/2026-11-04_09-26-47_v2_normal_symmetric_1024/model_2999.pt`。
导出目录：该运行目录内的 `exported_verified/`。

## 方法

1. 对照训练时保存的 env.yaml，检查当前观测和动作配置一致；加载AMP检查点时也校验参考数据哈希和AMP配置。
2. 使用 RSL-RL OnPolicyRunner.export_policy_to_onnx，它内部调用策略 as_onnx 与 torch.onnx.export，opset 18。
3. 导出 actor 的确定性输出以及训练得到的观测归一化统计；不导出 critic、判别器、优化器和经验缓存。
4. 将外部权重合并到 policy.onnx 单文件，用 onnx.checker 做结构检查。
5. ONNX Runtime CPU 与原始 PyTorch GPU 策略处理相同的真实仿真观测，逐项检查23维动作；容差 atol=1e-4，rtol=1e-4。
6. 实际使用 ONNX 输出驱动4个仿真机器人250步（每个5秒），采集1000条对照样本。此检查不替代长期步态评估或实机测试。

## 输入输出

输入 `obs`：float32，固定形状 `[1,390]`。输出 `actions`：float32，固定形状 `[1,23]`。

单帧78维 = 身体角速度3 + 投影重力3 + 速度指令3 + 相对默认姿态的关节位置23 + 关节速度23 + 上次动作23。使用5帧历史，共390维。

本次训练的 history_order 是 term：先拼某一观测项的5帧，再拼下一项；每项内部由旧到新。不能直接按“完整第1帧、完整第2帧……”拼接。关节速度、身体角速度等还需按训练配置缩放。训练YAML完整保存在导出目录。

ONNX内部带归一化，不要在输入前重复做同样的归一化。历史缓存仍由外部程序维护。输出是原始策略动作，不是力矩，也不是最终关节角度：

```
action = clip(raw_action, -1, 1)
target = clip(offset + scale * action, target_clip)
```

逐关节映射、观测项顺序、时间间隔和数组维度见 `policy_metadata.json`。上次动作观测使用wrapper裁剪后的动作，不是最终目标角度。仿真仍负责PD控制；本脚本尚不是实机部署程序。

## 复现

```bash
cd /home/huangjianing/robot_lab_clone
# 验证额外依赖，当前已安装；若uv sync清理了它可重新安装。
uv pip install --python .venv/bin/python onnxruntime==1.31.1
env -u PYTHONPATH .venv/bin/python scripts/export_validate_hunter130_onnx.py \
  --checkpoint logs/rsl_rl/hunter130_amp_v2/2026-11-04_09-26-47_v2_normal_symmetric_1024/model_2999.pt
```

`validation.json` 记录检查点和ONNX哈希、版本、误差和是否通过；`validation_samples.npz` 保留真实输入及两种推理结果。生成文件在被Git忽略的logs目录里，目前没有上传GitHub。
