# Hnuter R18 · 6 kg NUC 只读台架版 v2

**程序订阅 PX4 的状态，在 NUC 上运行原始 seed162-update400 网络，把关节估计、推理结果和交接预演写入本地日志。** 九路候选值不会发送给飞控。程序不请求切模式、解锁、改参，也不启动外部控制器或 DDS Agent。

## 首次上机

台架测试前卸下全部桨叶，保持飞控未解锁。按现场流程启动已有 PX4、定位和 DDS 链路。台架测试不需要另开旧 R18 直控程序。参考 [PX4 执行器测试注意事项](https://docs.px4.io/main/en/config/actuators) 和 [ROS 2 话题与对时](https://docs.px4.io/main/en/ros2/user_guide)。

在含有 r18 启动文件的目录运行。自检无需 ROS 2、网络或 GPU。

```bash
./r18 verify
./r18 self-test
./r18 bench --seconds 60
```

- **bench** 接收真实姿态、角速度、位置、速度和飞控状态。执行器输入固定为 6 kg 模型悬停指令，日志标记 model_trim。适合未解锁时没有有效电机回显的台架。飞控状态缺失、失效或显示已解锁时不能继续有效推理。此模式用于核对时序、坐标和运行环境，无法验证实际舵机响应。
- **live** 仍然只读。额外订阅 PX4 真实电机、舵机指令回显，日志标记 reported。只使用同一发布时间的五路电机和四路舵机值，不接受非数值、越界或反转掩码不匹配的值。回显缺失时记录原因并等待。保持未解锁，台架没有回显时使用 bench。
- **replay** 用保存的观测与回显重新运行策略，核对网络动作、上一拍动作、关节估计、九路输出和过渡曲线。复核记录来自同一版本时运行以下命令，目录替换为终端显示的实际路径。

```bash
./r18 live --seconds 60
./r18 replay runs/记录目录
```

Ubuntu 24.04 x86-64、Python 3.12、ROS 2 Jazzy 和与飞控匹配的 px4_msgs。附带单线程 ONNX Runtime 1.20.1。脚本在 ROS 环境未加载时尝试 /opt/ros/jazzy，默认尝试 ~/px4_ws_ros2/install/local_setup.bash。自定义工作区可指定环境变量 R18_PX4_SETUP 指向其 install/setup.bash。沿用已有 ROS_DOMAIN_ID。命名空间如 /px4_1 可用 --prefix /px4_1。默认使用当前进程获准的 CPU 并排除 4、5，允许核为空时退出。四核机可用 CPU 0～3。

## 如何判读结果

每次运行在 runs 下创建一个以 UTC 时间命名的独立目录。可以用 --out 指定父目录。默认持续 60 秒，--seconds 0 持续到 Ctrl+C。session.json 记录模型和话题，ticks.jsonl 逐周期记录输入与结果，summary.json 汇总有效帧、运行中断和耗时。

| 字段 | 含义 |
|---|---|
| valid、invalid、skipped_slots | 有效推理、无效周期、调度跳过的周期数。节点启动等待 DDS 发现期间也会计入无效周期 |
| breaks_after_valid、longest_consecutive | 进入有效推理后中断的段数，连续有效帧数的最大值 |
| preview_full_frames | 连续预热和 1 秒过渡之后，预演值完全等于 R18 候选值的帧数。没有实际接管 |
| inference_us、lateness_us | 从舵角估计到预演结束的计算时间、调度迟到时间，单位微秒 |
| observation_interval_us | 同一连续段中相邻观测时刻的间隔，期望 10000 μs。须与断段和跳过计数一起判读 |
| latest、att、gyro、pos、motor、servo | 每组三元数依次为源时间、发布时间和接收单调时间。前两项在对时后的 PX4 时间轴，第三项在 NUC 单调时间轴。执行器按发布时刻配对 |
| goal_us、deadline_us、consume_us、infer_start_us、infer_end_us | 观测目标时刻及本机调度、消费和计算时间。goal_us 为对时后的时间，其余为单调时间 |
| echo、estimated_rad、r18、preview | 物理量回显、估计角、纯网络候选和交接预演。九路顺序为 rj2、lj2、rj1、lj1（rad）再接 xyj1～xyj5（N） |
| servo_delta_deg、main_delta_N、tail_delta_N | 网络候选相对输入回显的最大舵角差、主桨合力标量差和尾推差。推力由指令换算 |
| arrivals | 新收到的各话题时序，每项依次为话题、源时间、发布时间、回调接收单调时间。按时间戳判读，边界处可能跨记录行。对照相邻源时间差和相邻接收时间差可定位延迟 |
| total_late_us、prior_tick_done_us | 相对原计划的迟到时间，含跳过周期。上一拍完成写日志的单调时间 |
| reason | 该拍失败原因。缺失数据、时钟跳变、估计器重置、模式变化、超时等都会清空历史并重新预热 |

退出码 0 表示至少完成一段预演，期间未检测到有效推理断段或调度跳拍。2 表示收不到有效数据或接收出错，3 表示有数据但连续时长不足以达到预演终点，4 表示曾完成预演但出现过断段或调度跳拍。自检和运行结果不构成实飞放行。

## 数据来源与采样约定

- 基本话题为 /fmu/out/vehicle_attitude、vehicle_angular_velocity、vehicle_local_position_v1 和 vehicle_status_v1。live 还读 actuator_motors、actuator_servos，均在同一个 /fmu/out 前缀下。需要有效位置和速度。采用 BEST_EFFORT、VOLATILE，订阅队列深度 16。状态由 NED/FRD 转到 ENU/FLU。使用 PX4 估计点的位置与速度，未校正传感器到模型质心的杆臂。
- 每 10 ms 取目标时刻前移 15 ms 的数据，用已到达的两侧样本对姿态做球面插值、对角速度做线性插值，跨度上限 12 ms。位置与速度按低频话题插值，跨度上限 35 ms。缺右样本时最多保持 30 ms，并记录 position_hold_us。执行器使用目标时刻以前的最近配对回显，最大年龄 30 ms。状态年龄上限 1 秒。时钟采用与机载系统时间同步的微秒时间戳，不能把飞控开机计时直接当作 Unix 时间。
- 角度估计含一阶滞后、速率限制及由同侧电机指令决定的带载偏转。实机没有轴角反馈，回显只代表指令。默认一级零偏 0°，--primary-deg 9 仅供观察零偏假设的敏感性。不能据此确认机械零位、反馈精度或真实推力。
- 网络每个有效周期都运行。前 3 秒跟随当前位姿，再固定当时的位置与姿态作为预演目标。第 5 秒开始在弧度和牛顿空间使用悬停线性模型分解的两条曲线混合，1 秒后预演等于限幅后的 R18 候选。目标与混合仅用于日志，台架的状态始终来自飞控。模型的输出中心约 58.88 N，尾桨占比约 7.13%，为 6 kg 仿真假设，原网络权重不变。
- 时钟跳变或出现异常后不追赶补算。scheduler.skip 或 scheduler.late 表示调度迟到，tick.overrun 表示该拍超过期限，att.no_right、gyro.span 等表示当时样本不足，echo.unpaired 表示暂时缺少同时间的回显。clock_domain 或 status.stale 时先检查 DDS 时间同步。pos.invalid 时检查定位和速度有效位。fixture.requires_disarmed 表示台架模式未收到未解锁状态。
- 需要源码重编时设置 ONNXRUNTIME_ROOT 指向对应 C++ SDK，再运行 ./build.sh。构建需要 Eigen3 和 C++17。更换二进制后应独立核对来源并重新生成校验清单，正常使用无需编译。
