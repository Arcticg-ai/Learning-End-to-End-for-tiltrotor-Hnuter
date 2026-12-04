# Learning-End-to-End-for-tiltrotor-Hnuter

Hnuter 倾转旋翼的实时九路闭环控制。策略以 100 Hz 从 Gazebo 状态和机体运动参考生成四路舵机目标角和五路旋翼推力。离线因果教师提供闭环动作示范，机体几何提供局部逆响应标签。推理时，单个 ONNX 图按参考姿态融合常规与大横滚响应，并处理执行器限幅。

![Hnuter 控制框架](docs/framework.svg)

## Gazebo 验证

三个种子分别通过 66/66 条独立轨迹、132/132 次受扰持续恢复和 24/24 项历史回归。无扰轨迹使用全程 5 cm／2° 判据。本仓库携带 Seed 161 的最终 ONNX 和两条三轴大复合姿态参考。Gazebo 验证使用仿真状态真值和 10 ms 角速度观测延迟。详细结果见 [验收记录](docs/acceptance.json)。

## 构建并运行

需要 Python 3.10+、CMake、C++17、Gazebo Harmonic (`gz-sim8`)、Eigen3、JsonCpp 和 ONNX Runtime C++ 发行包。原实验使用 ONNX Runtime 1.20.1。`ONNXRUNTIME_ROOT` 指向包含 `include/` 和 `lib/` 的目录。`HNUTER_MESH_ROOT` 指向原机型的 `model/meshes`，其中包含 `base_link.STL`、`l1.STL`、`l2.STL`、`r1.STL`、`r2.STL` 和 `xy1.STL` 至 `xy5.STL`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build --parallel
python3 sim/run_demo.py \
  --plugin build/libHnuterMatchedTeacher.so \
  --meshes "$HNUTER_MESH_ROOT" \
  --out runs/demo
```

使用 `--case triple_a11` 或 `--case triple_b16` 可单独运行一组。结果保存在 `pose_report.json`、`execution.json`、`samples.csv` 与 `actuators.csv`。示例参考文件包含机体参考与起始配平，后续动作由 ONNX 闭环生成。

## 训练源码

`training/distill_wrench_response.py` 拟合动作增量与局部逆响应。`training/compose_roll_response.py` 组合常规和大横滚检查点并导出 ONNX。训练读取按轨迹划分的 `teacher.npz`，其中包含 `raw[N,103]`、`target[N,9]`、`mask[N,9]` 和 `wrench[N,6]`，以及 `case`、`family`、`time`。完整训练数据和机体 STL 由原研究项目提供。

可选的因果教师插件用于重新采集监督数据。使用带 `split=train`、`family` 和 `precision_goal_100hz` 的训练参考计划，名义轨迹经全程 5 cm／2° 检查后再打包。正式训练也接收按同一格式保存的受扰恢复和大横滚样本。

```bash
python3 -m pip install -r training/requirements.txt
cmake -S . -B build -DBUILD_CAUSAL_TEACHER=ON -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build --parallel
python3 sim/run_demo.py --teacher --plugin build/libCausalAirborneTeacher.so \
  --meshes "$HNUTER_MESH_ROOT" --reference "$TRAIN_REFERENCE" --out runs/teacher
python3 training/pack_teacher.py runs/teacher --out runs/nominal/shard_000/teacher.npz
python3 training/distill_wrench_response.py --data "$NOMINAL_CORPUS" \
  --feedback "$RECOVERY_CORPUS" --additional "$LARGE_ROLL_CORPUS" \
  --geometry training/geometry.json --policy training/causal_teacher.json \
  --output runs/fitted --seed 161 --updates 2600 --bound-correction
```

拟合时每个轨迹族需提供多条独立轨迹，以便按整条轨迹留出验证。导出组合策略时，使用 `compose_roll_response.py --help` 查看两个分支检查点、教师配置和几何的参数。
