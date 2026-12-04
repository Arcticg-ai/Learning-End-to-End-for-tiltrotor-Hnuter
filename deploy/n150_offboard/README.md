# Hnuter N150 Offboard 部署包

适用环境为 Intel N150、Ubuntu 24.04 x86-64、ROS 2 Jazzy。包内含 Seed 161 ONNX、预编译推理节点、与当前 Hnuter 固件匹配的 `px4_msgs`、CPU 版 ONNX Runtime 及 Micro XRCE-DDS Agent。固定模型与软件版本见 `RELEASE.json`。

## 解包与本机验证

如果 N150 还未安装 Jazzy，先配置 ROS 2 软件源，再安装运行依赖。[ROS 2 Jazzy Ubuntu 软件包文档](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)

```bash
sudo apt install ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp libjsoncpp25 libssl3t64
sudo apt install python3-numpy python3-scipy  # 运行回放自检
tar -xzf Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64.tar.gz
cd Hnuter-N150-Offboard-Seed161-Ubuntu24-amd64
./hnuter check
./hnuter self-test
```

`check` 校验文件、共享库和消息类型。`self-test` 用包内 200 帧 Gazebo 记录，在仅本机 DDS 测试话题上验证 9 路输出和参考断流联锁。运行节点使用随包二进制。

## 连接 PX4 与影子运行

启动 Agent，使用与 PX4 固件配置匹配的端口，UDP 与串口配置任选其一。[PX4 uXRCE-DDS 文档](https://docs.px4.io/v1.17/en/middleware/uxrce_dds)

```bash
./run-agent udp4 -p 8888
# 串口示例中的设备和波特率按 N150 与 PX4 实际配置填写
# ./run-agent serial -D /dev/serial/by-id/DEVICE -b 921600
```

在另一个终端运行节点。PX4 启动时配置了 DDS 命名空间的情况下，在各模式后加 `--px4-namespace NAME`。节点和参考发布端应使用与 PX4 一致的 DDS 域。

```bash
./hnuter shadow
```

| 话题 | 约定 |
| --- | --- |
| `/fmu/out/vehicle_odometry` | PX4 `VehicleOdometry`。位置和姿态使用 NED／FRD；线速度支持 NED 或 BODY_FRD。节点转换到 ENU／FLU，并把速度换算到 Gazebo 所用的质心点。时间戳由 uXRCE-DDS 同步。 |
| `/fmu/out/vehicle_status_v1` | PX4 `VehicleStatus`。仅在配置标定的消息模式中订阅。 |
| `/hnuter_pwm_bridge/reference` | 外部参考源持续发布 `nav_msgs/Odometry`，间隔 10 ms，使用同步 ROS 时间戳。`frame_id=enu`、`child_frame_id=base_link`。位姿是 ENU 世界系，twist 是 FLU 机体系。 |
| `/hnuter_pwm_bridge/commands` | 9 路物理指令。顺序 `rj2, lj2, rj1, lj1`（rad），随后 `xyj1…xyj5`（N）。观察量使用最近一次已下发的舵机目标，推理与推力 100 Hz，舵机目标锁存 50 Hz。 |

```bash
source ./ros-env.bash
ros2 topic hz /fmu/out/vehicle_odometry
ros2 topic echo /hnuter_pwm_bridge/commands
```

## Offboard 台架接口

`config/calibration.template.json` 给出当前九路通道顺序。标定文件使用接管前已下发的 9 路 `initial_issued_command`、PX4 消息内从 0 开始的 `px4_index`，以及至少两个实测 `[角度 rad 或推力 N, 归一化值]` 曲线点。物理数值递增、归一化曲线单调，电机零推力对应零指令。第五路旋翼需要确认支持正负推力。

```bash
./hnuter packets --calibration ./measured-calibration.json
./hnuter offboard-bench --calibration ./measured-calibration.json
```

`packets` 在 `/hnuter_pwm_bridge/px4/` 输出测试消息。`offboard-bench` 将 `offboard_control_mode`、`actuator_motors` 和 `actuator_servos` 映射到 PX4 `/fmu/in/`。执行器消息要求新鲜状态、Armed／Offboard 和连续参考。模式切换与解锁由 PX4 操作端负责。已接管时发生断流，节点停发执行器消息并锁定停发状态，PX4 执行配置的失联回退。

**当前验收范围是影子运行、SITL 和台架。** Gazebo 90 秒复测中，+180° 横滚通过，两路一级舵机在末段贴近限位。44 号复合姿态在负载响应下最终失稳。实机飞行验收还需实测舵机负载响应和限位、让 44 号通过持续保持，并核对台架上的通道方向、旋翼推力和 Offboard 失联回退。原始汇总见 `validation/`。

## 从仓库重新打包

在 Ubuntu 24.04 x86-64 按 [桥接节点构建说明](../px4_ros2/README.md) 准备依赖。在仓库根目录运行以下命令。`GAZEBO_RUN` 指向启用了 `--pwm-no-feedback` 且包含 `triple_a11` 的 Gazebo 输出。`VALIDATION_DIR` 指向已解包版本的 `validation/`，其中保存对应基线的验收汇总。`AGENT_PREFIX` 指向已安装 Micro XRCE-DDS Agent 2.4.3 及打包脚本所列共享库的目录。

```bash
bash deploy/n150_offboard/package.sh ./runs/n150-offboard "$GAZEBO_RUN" \
  "$VALIDATION_DIR" "$PX4_MSGS_WS" "$ONNXRUNTIME_ROOT" "$AGENT_PREFIX"
```
