# G4 · 固定 PD 外环＋解析 DLS

前馈＋PD 计算六维力和力矩，解析阻尼最小二乘（DLS）计算九路增量。这里保留两个运行实现，均无 PPO 更新。

- **G4_0** 使用 [pd-dls.onnx.gz](pd-dls.onnx.gz) 展开解析求解，使用四组对照的接管和阻尼逻辑。训练参数为零。
- **DLS** 使用 [C++ 原生求解器](native/native_dls.hpp)，对应历史 Gazebo 对照的 `stress_native_dls=true`。该模式由原生函数输出控制量。旧接口加载的占位图不作为策略发布。

两个版本的执行器处理和计算路径不同，分别记录成绩。原生实现对应的 SHA-256 是头文件哈希，其余行对应解压后的 ONNX。

| 模型 | 文件 | 常规 /6 | 保持 /3 | 受扰 /5 | 快速 /6 | 终点 /100 |
|---|---|---:|---:|---:|---:|---:|
| DLS | [native_dls.hpp](native/native_dls.hpp) | 6 | 3 | 5 | 0 | 19 |
| G4_0 | [pd-dls.onnx.gz](pd-dls.onnx.gz) | 6 | 3 | 5 | 0 | 14 |

ONNX 输入为 [批量, 103] 的 observations，输出为 [批量, 9] 的 actions。 结构化接口用观测下标 62–65 表示四个实测关节角速度，单位为 rad/s。保留首拍锚定、50 Hz 舵机锁存和外部阻尼。

[逐项记录](cases.csv) · [接口与 SHA-256](models.json) · [测试标准与复核工具](../README.md)
