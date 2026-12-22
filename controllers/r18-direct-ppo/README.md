# Hnuter 原版 R18 直接动作 PPO

[原始 Gazebo 控制器](original/neural84.cpp) · [84 维观测扩展](original/obs_extra.hpp) · [机载 C++ 推理](onboard/controller.hpp) · [模型来源及校验值](original/policies.json)

机载入口提供 CPU 自检与只读影子推理。运行时从标准输入接收测量数据，在标准输出写出四路舵机目标角和五路旋翼推力。程序没有连接 PX4、发布执行器消息、切换模式或解锁的功能。

## Ubuntu 24.04 x86-64 / N150

完整克隆后在仓库根目录运行，预编译版仅需 Python 3 标准库和系统 C++ 运行库。自检在本地完成，无需训练环境、GPU、ROS 2 或 Gazebo。

```bash
python3 controllers/r18-direct-ppo/r18.py self-test
```

命令会校验文件、回放四套模型并检查重复时间戳、缺列和非数值输入。成功结尾为 `PASS: 4 controller(s), 1436 frames, no actuator transport`。每个模型对应 359 帧无外加观测噪声的独立 Gazebo 记录，含悬停和横滚 +90° 目标切换。程序从原始测量重建观测，逐帧对照插件记录的 84 维观测、九路网络动作和四路目标角。旋翼推力依据原版动作和缩放规则折算。p50、p99 为本机单拍推理耗时，单位微秒，排除输入输出，不能替代实机闭环时序测量。

| 参数值 | 用途 |
|---|---|
| `seed162-update200` | 默认，首批 Gazebo 实验的 Seed 162 |
| `seed161-update200`、`seed163-update200` | 同批的另外两个种子 |
| `seed162-update400` | 后续冻结的原版基线，原仓库对照表里的 R18 |

```bash
cd controllers/r18-direct-ppo
python3 r18.py verify
python3 r18.py self-test --model seed162-update400
python3 r18.py example | python3 r18.py stream > shadow.csv
```

`example` 和 `stream` 都可传入相同的 `--model`。完整克隆时，启动器从仓库已有的 N150 压缩包仅提取经过 SHA-256 核验的 ONNX Runtime 1.20.1 动态库。Seed 161 的 Offboard 程序及其模型均不运行。需要在无网络的机载机上使用时，在克隆的仓库根目录运行 `python3 controllers/r18-direct-ppo/pack.py`，将生成的 `Hnuter-R18-CPU-amd64.tar.gz` 及同名校验文件复制到机载机。

```bash
sha256sum -c Hnuter-R18-CPU-amd64.tar.gz.sha256
tar -xzf Hnuter-R18-CPU-amd64.tar.gz
cd Hnuter-R18-CPU-amd64
python3 r18.py self-test
```

## 控制接口

每行正好 29 个 CSV 数值，无表头。每个进程对应一次连续回放，跨回合或估计器重置时重启进程。原版策略每拍间隔 10 ms，影子程序拒绝偏离 10 ms 超过 2 ms 的记录，不补值。它按输入到达推理，离线回放会尽快完成。调用方负责信号采集、时间同步和断流检测。

| 列，按 1 开始 | 数值与坐标系 |
|---|---|
| 1 | 单调时间戳，秒 |
| 2–4、5–8 | base_link 原点在 ENU 世界系的位置 m、FLU 机体系到世界系四元数 w,x,y,z |
| 9–11、12–14 | base_link 质心点在世界系的线速度 m/s、机体系角速度 rad/s |
| 15–18 | 实际关节角 rad，固定顺序 rj2、lj2、rj1、lj1 |
| 19–22 | 该时刻已锁存的四路舵机目标 rad，顺序同上，仿真保持周期 20 ms |
| 23–25、26–29 | 期望位置 m、期望姿态四元数，同一世界系，w,x,y,z |

输出含表头，时间戳后依次为上述四路角度 rad 和 xyj1 到 xyj5 的推力 N。前四路旋翼单向，第五路双向。推理端保留上一拍九路动作、四拍关节和角速度历史、关节速度估计、已锁存指令与误差、保持窗口，首次接入从零动作历史初始化。角度按配平加 0.25 倍动作、推力按配平加 0.5 倍动作换算后施加仿真限幅。原始推理不使用解析分配或轨迹教师。

**硬件接口差异**　原版使用真实关节位置反馈。只有 PWM 指令的机载接口缺少第 15–18 列，不能将目标角复制为测量角来宣称复现。PX4 原始 NED/FRD 状态需转换，质心速度要用正确参考点。模型中的配平、力矩、行程与推力上限属于仿真参数，未经当前实机标定。部分大姿态存在持续关节往复。自检通过仅证明软件输出一致。

## 由源码构建

Linux 需要 CMake、C++17、Eigen3 和匹配架构的 ONNX Runtime C++ SDK。设置 `ONNXRUNTIME_ROOT` 指向含 include 与 lib 的 SDK 目录。从仓库根目录执行下列命令。

```bash
cmake -S controllers/r18-direct-ppo -B build-r18 -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build-r18 --parallel 2
python3 controllers/r18-direct-ppo/r18.py self-test --binary build-r18/r18-shadow
```

安装 Gazebo Sim 8 和 jsoncpp 开发包后，配置时追加 `-DR18_GAZEBO=ON` 可编译原插件。原插件依赖外部仿真机体、关节插件和试验协议，机载自检完全独立。模型常数来自 [sim/model_manifest.json](../../sim/model_manifest.json)。原始源码的 SHA-256 与 Gazebo 运行记录一致。测试样本各行前 29 列为输入，随后为 84 维期望观测、9 维动作和 4 个期望舵机目标角。


## 第 400 轮历史对照

保留种子 162 第 400 轮的九路直出策略。PPO 通过同一网络完成运动控制与执行器协调。Gazebo 测试使用原来的 84 维观测和目标接口，设置 `direct_follow_reference=true`，没有中间六维分配接口。

该版本用于对照早期端到端路线。这里使用 120 项统一测试的门槛，原有宽松到达指标另计。

| 模型 | 文件 | 常规 /6 | 保持 /3 | 受扰 /5 | 快速 /6 | 终点 /100 |
|---|---|---:|---:|---:|---:|---:|
| R18 | [seed162-update400.onnx.gz](seed162-update400.onnx.gz) | 0 | 0 | 0 | 0 | 4 |

ONNX 输入为 [批量, 84] 的 observations，输出为 [批量, 9] 的 actions。

[逐项记录](cases.csv) · [接口与 SHA-256](models.json) · [测试标准与复核工具](../README.md)
