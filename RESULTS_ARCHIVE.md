# 实验结果归档（RESULTS_ARCHIVE）

用于记录冻结后的基线测试、冗余诊断、结构化压缩对比及端到端 Cortex 验收结果（正结果与负结果均保留）。

## Phase 1：Qwen2.5 参数冗余与四领域激活基线

| Run Name | 基座模型 | 运行环境 | 关键指标 / 发现 | 产物路径 / 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `phase1_qwen25_1p5b_probe_v1` | Qwen2.5-1.5B-Instruct (28L, $d_{\text{ff}}=8960$) | PlatforMax RTX 4090 24GB (`bf16`, 7.28s) | `dead=0.23%`, `shared=98.31%`, `single_domain=0.28%`; Top-5 高余弦层 `[25, 16, 15, 14, 26]` (最高 0.9627); `down_proj` 静态近满秩 (`r90≈70–77%`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_1p5b_probe_v1`（1.5B 已被压得较紧，留作对照组） |
| `phase1_qwen25_3b_probe_v1` | Qwen2.5-3B-Instruct (36L, $d_{\text{ff}}=11008$) | PlatforMax RTX 4090 24GB (`bf16`, 37.07s) | `dead=11.66%` (**50×**), `shared=84.62%`, `single_domain=1.01%` (**3.6×**); `Layer 1–2` 稀疏 90%–98% 且 `r90` 仅 35%–46%; 中段平台 `Layer 17–25` (最高 `Layer 21` cosine 0.9691); 关键突刺保护层 `Layer 30` (`rel_delta=0.713`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_3b_probe_v1`（**选定为 Phase 2 主攻基座**） |

## Phase 2：最小功能表达压缩对比（待执行）

| Run Name | 基座模型 | 方法与目标层 | FFN 压缩率 | PPL / Logits KL | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| *(待 Phase 2A 完成后归档)* | - | - | - | - | - |
