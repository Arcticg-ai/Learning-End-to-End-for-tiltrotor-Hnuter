# 源码与运行接口

## G1–G4 实验

- [actors.py](factorial/actors.py) 按实验组选择外环与分配器，包含解析雅可比和阻尼最小二乘求解。
- [train.py](factorial/train.py) 包含训练循环与 PPO 更新。[trials.py](factorial/trials.py) 生成任务，[graph_ops.py](factorial/graph_ops.py) 实现批量计算。[design.json](factorial/design.json) 记录原始源码哈希与预算。
- [结构化模块](structured/) 保留网络构造、非线性反馈与实测关节角速度处理。[原始监督训练实现](../../training/) 包含机体几何和逆响应矩阵学习。
- [原生分配器](../g4-pd-dls/native/native_dls.hpp) 通过 Gazebo 插件的 `stress_native_dls=true` 开启。四组对照中的 G4_0 使用独立的 ONNX 求解图。

Python 训练代码是实验快照。重新训练还依赖实验机上的 Isaac Lab、任务采样与环境适配模块、监督起点 S0 和完整训练数据。模型提取、结果复核以及下方插件编译可独立进行。

## Gazebo 接口

[对照插件](gazebo/src/matched.cpp) 保留测试时的控制分支，物理步进 400 Hz，策略 100 Hz，舵机关节目标 50 Hz。插件沿用仓库中四个公共头文件。下列命令从仓库根目录构建单独的 `libCompare.so`，使用 Gazebo Sim 8、gz-plugin2、Eigen、jsoncpp 和 ONNX Runtime C++。将 ONNXRUNTIME_ROOT 指向解压的 C++ 发行目录。

```bash
cmake -S controllers/source/gazebo -B build-compare -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build-compare -j1
```

[机体配置](gazebo/gazebo_model.json) · [执行器配置](gazebo/gazebo_contract.json) · [观测与输出解码](gazebo/src/legacy_actor.hpp) · [首拍锚定](gazebo/src/action_anchor.hpp)

| 模型 | 观测 | 测试接口要点 |
|---|---:|---|
| R18 | 84 | 直接目标跟踪，保留旧观测构造 |
| 结构化 A、G1–G4、G3 输入修正 | 103 | `first_only` 首拍锚定，零起始下标 62–65 写入四个实测关节角速度，阻尼由插件施加 |
| 旧 Seed 161 | 103 | 原版参考跟踪接口，保留原有关节状态估计 |
| 原生 DLS | 103 | 同步构造观测后调用 C++ 求解器 |

ONNX 输出为九路归一化动作。解码先将动作裁剪至 [−100, 100]，前四路乘 0.25 rad 加舵机配平，后五路乘 0.5 N 加旋翼配平。随后执行分支对应的阻尼、限幅和锁存。完整闭环还需要测试世界、参考计划与插件配置。不同分支即便输入维数相同，也需要对应的观测构造。

四组对照使用 `F14_ON=1`、`F14_GAIN=60`、`F14_ROTOR=0`。0.6 是关节反馈阻尼的比例，独立于舵机物理 PD 增益。输入修正前后的计划哈希可在各自的 cases.csv 中逐项比较。
