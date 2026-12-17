# 旧 Seed 161 · 固定 PD 外环＋监督学习分配

旧 Seed 161 使用刚体前馈和 PD 外环。分配网络从示范和机体几何标签学习 9×6 逆响应矩阵，再据此计算九路增量。此处的权重来自监督学习。

[已归档模型](../../models/seed161.onnx.gz) · [几何监督](../../training/distill_wrench_response.py) · [响应融合](../../training/compose_roll_response.py)。解压后的 SHA-256 以 `8cb7bb8fea87` 开头。N150 Dual161 使用另一份权重。

| 模型 | 文件 | 常规 /6 | 保持 /3 | 受扰 /5 | 快速 /6 | 终点 /100 |
|---|---|---:|---:|---:|---:|---:|
| S161 | [seed161.onnx.gz](../../models/seed161.onnx.gz) | 6 | 3 | 5 | 0 | 19 |

ONNX 输入为 [批量, 103] 的 observations，输出为 [批量, 9] 的 actions。

[逐项记录](cases.csv) · [接口与 SHA-256](models.json) · [测试标准与复核工具](../README.md)
