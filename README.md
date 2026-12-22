# Learning-End-to-End-for-tiltrotor-Hnuter

[**原版 R18 控制代码及机载 CPU 自检**](controllers/r18-direct-ppo/README.md) · 84 维输入、九路直出。提供首批第 200 轮的三个种子和第 400 轮冻结基线。运行 `python3 controllers/r18-direct-ppo/r18.py self-test` 验证推理，输出仅供记录。

[**控制器对照与模型下载**](controllers/README.md) · G1–G4 外环与分配对照、R18、结构化 A、旧 Seed 161、原生 PD＋DLS。以下部署说明对应原版 Seed 161。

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

## 无反馈 PWM 压测

在上述命令中加入 `--pwm-no-feedback --servo-response sim/protocol/feetech_pwm_stress.json`，可复现 7.4 V 舵机响应压测。要对照实测角观测，使用相同的响应配置并省略 `--pwm-no-feedback`。策略读取最近一次已锁存的舵机目标角，记录仍保留 Gazebo 关节真值，供评估指令与实际角度的差异。

压测沿用 50 Hz 指令锁存与原执行器限幅，叠加负载相关的响应。当前配置将额外传输延迟设为 0。配置以飞特空载速度和堵转力矩为尺度，负载响应曲线为仿真假设。`actuators.csv` 依次记录下发目标 `target0` 至 `target3`、加入响应后的内部目标 `internal_target0` 至 `internal_target3`，以及实际关节角 `joint0` 至 `joint3`。

首轮 8 项全部通过全程 5 cm／2° 和末段关节摆幅验收。延长到 90 秒后，+180° 横滚和 A11 三轴复合轨迹仍达标，44 号复合姿态在负载响应下从 46.01 s 起超出位姿门槛，真实角与目标角两组表现一致。

## N150 Offboard 部署

预编译包适用于 Ubuntu 24.04 x86-64 和 ROS 2 Jazzy。包内含 Seed 161 ONNX、PX4 桥接节点、DDS Agent、标定模板和回放自检。解包后运行 `./hnuter check` 和 `./hnuter self-test`，再启动 `./hnuter shadow`。

- [N150 部署包](deploy/n150_offboard/artifacts/Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64.tar.gz)
- [SHA-256 校验文件](deploy/n150_offboard/artifacts/Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64.tar.gz.sha256)
- [安装和 Offboard 台架使用文档](deploy/n150_offboard/README.md)
- [N150／PX4 ROS 2 接口源码与构建说明](deploy/px4_ros2/README.md)

部署包已通过本机 DDS 回放和未解锁 PX4 SITL 的话题验证。实机飞行还需完成执行器标定，并通过 44 号复合姿态的持续保持验收。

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
