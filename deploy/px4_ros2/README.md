# Hnuter 无反馈 PWM 接口

在 N150 上运行 ONNX，PX4 通过 uXRCE-DDS 提供状态。默认启动影子模式，输出 4 路舵机角度（rad）和 5 路旋翼推力（N），顺序为 `rj2, lj2, rj1, lj1, xyj1…xyj5`。网络使用上一个已锁存的舵机目标。策略和推力指令为 100 Hz，舵机指令按两拍一次更新为 50 Hz。

## 构建与影子运行

Ubuntu 24.04 需要 ROS 2 Jazzy、与 PX4 固件同版本的 `px4_msgs`、Eigen3、JsonCpp 和 ONNX Runtime C++。ONNX Runtime 1.20.1 与 Gazebo 验证一致。在仓库根目录构建。

```bash
source /opt/ros/jazzy/setup.bash
source "$PX4_MSGS_WS/install/setup.bash"
gzip -dc models/seed161.onnx.gz > /tmp/hnuter_seed161.onnx
cmake -S deploy/px4_ros2 -B build-px4 -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build-px4 --parallel 2
./build-px4/pwm_bridge --ros-args -p model:=/tmp/hnuter_seed161.onnx \
  -p manifest:="$PWD/sim/model_manifest.json"
```

| 话题 | 类型与约定 |
| --- | --- |
| `/fmu/out/vehicle_odometry` | `px4_msgs/VehicleOdometry`，位置与姿态使用 NED／FRD，线速度支持 NED 或机体系 FRD。节点转换到 ENU／FLU，并把线速度换算到 Gazebo 所用的质心点。里程计位置应与飞控机体坐标原点一致。 |
| `/hnuter_pwm_bridge/reference` | `nav_msgs/Odometry`，`frame_id=enu`，`child_frame_id=base_link`。位姿是 ENU 世界系，线速度和角速度是 FLU 机体系。参考以 10 ms 采样间隔下发，并使用与 uXRCE 同步后的 PX4 时间戳相同的 ROS 时钟。悬停时持续下发固定参考。 |
| `/hnuter_pwm_bridge/commands` | `std_msgs/Float64MultiArray`，供记录和核对的 9 路物理单位指令。影子模式可设置 `shadow_initial_command` 为上一组已下发指令，默认使用仿真悬停配平。 |

## PX4 消息输出

设置 `calibration` 为实测的标定 JSON 后，节点生成 `~/px4/actuator_motors`、`~/px4/actuator_servos` 和 `~/px4/offboard_control_mode`。电机和舵机消息要求收到新鲜的 `VehicleStatus` 且已在 Armed／Offboard 状态。当前固件使用 `/fmu/out/vehicle_status_v1`，节点按 `px4_msgs` 消息版本选择话题。状态重置、参考断流、超时、退出 Offboard 会停止消息。输出曾经启用的情况下，中断后需重启节点。节点只负责接口和推理，飞控模式切换、解锁和故障回退由 PX4 与操作端负责。

| 标定字段 | 要求 |
| --- | --- |
| `initial_issued_command` | 9 个物理单位数值，对应接管前最后下发的舵机角与旋翼推力。 |
| `channels` | 9 项，依照网络顺序。每项包括模型中的 `joint` 名、PX4 消息数组里从 0 开始的 `px4_index`、`points`。 |
| `points` | 实测曲线上的 `[目标角 rad 或推力 N, PX4 归一化值]`。物理坐标递增，归一化值单调，范围为 `[-1,1]`。支持舵机方向翻转。推力零点对应归一化零点，`xyj5` 需要覆盖正负推力。 |

当前验证覆盖 200 帧 Gazebo 回放、独立测试话题，以及未解锁 PX4 SITL 的 DDS 发现和状态接收。负载响应下，90 秒测试中的 44 号复合姿态失稳，接口当前用于影子验证和独立消息测试。实机联调需要 44 号通过持续保持验收，并确认 PWM 通道与方向、角度和推力曲线、第五路旋翼反转、接管前指令，以及 PX4 Offboard 失联回退。+180° 验证末段的两路一级舵机均在距 ±180° 边界 1° 以内，台架需确认实际限位余量。

## 本地回放

`verify_ros2.py` 从 `sim/run_demo.py --pwm-no-feedback` 生成的 `triple_a11` 日志回放前 200 帧。测试使用本地 DDS 和专用话题，使用合成标定曲线校验 PX4 消息通道和 100／50 Hz 更新，随后验证参考断流后的输出联锁。运行需 `python3-numpy` 和 `python3-scipy`。

```bash
ROS_DOMAIN_ID=161 python3 deploy/px4_ros2/verify_ros2.py \
  --bridge "$PWD/build-px4/pwm_bridge" --gazebo-run "$GAZEBO_RUN" \
  --model /tmp/hnuter_seed161.onnx --manifest "$PWD/sim/model_manifest.json"
```
