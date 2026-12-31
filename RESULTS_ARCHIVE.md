# 实验结果归档（RESULTS_ARCHIVE）

用于记录冻结后的基线测试、冗余诊断、结构化压缩对比及端到端 Cortex 验收结果（正结果与负结果均保留）。

## Phase 1：Qwen2.5 参数冗余与四领域激活基线

| Run Name | 基座模型 | 运行环境 | 关键指标 / 发现 | 产物路径 / 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `phase1_qwen25_1p5b_probe_v1` | Qwen2.5-1.5B-Instruct (28L, $d_{\text{ff}}=8960$) | PlatforMax RTX 4090 24GB (`bf16`, 7.28s) | `dead=0.23%`, `shared=98.31%`, `single_domain=0.28%`; Top-5 高余弦层 `[25, 16, 15, 14, 26]` (最高 0.9627); `down_proj` 静态近满秩 (`r90≈70–77%`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_1p5b_probe_v1`（1.5B 已被压得较紧，留作对照组） |
| `phase1_qwen25_3b_probe_v1` | Qwen2.5-3B-Instruct (36L, $d_{\text{ff}}=11008$) | PlatforMax RTX 4090 24GB (`bf16`, 37.07s) | `dead=11.66%` (**50×**), `shared=84.62%`, `single_domain=1.01%` (**3.6×**); `Layer 1–2` 稀疏 90%–98% 且 `r90` 仅 35%–46%; 中段平台 `Layer 17–25` (最高 `Layer 21` cosine 0.9691); 关键突刺保护层 `Layer 30` (`rel_delta=0.713`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_3b_probe_v1`（**选定为 Phase 2 主攻基座**） |

| `phase1_5_qwen25_3b_si_probe_v1` | Qwen2.5-3B-Instruct (8 领域, 尺度不变) | PlatforMax RTX 4090 24GB (`bf16`, 15.56s) | `si_dead=9.78%`（81.38% 集中于 L1–4），`si_cond_shared=99.63%`，`si_single_domain=0.028%`；L1–2 `down_col_norm_mean` 仅 0.23/0.37 排除尺度假象 | `/opt/data/private/cortex_workspace/runs/phase1_5_qwen25_3b_si_probe_v1` |
| `route_a_qwen25_3b_l1_4_v1` | Qwen2.5-3B-Instruct (`Layer 1–4` A0–A6 消融) | PlatforMax RTX 4090 24GB (`bf16`, 43.8s) | L1–4 砍除 **72.17%** FFN（全网 FFN 8.02%）：`A1_random` 崩溃（Held KL 0.463 / Top1 77.8%）；**`A6_rms_ridge_cal`** 在未见留出任务上达 **Held $E_{\text{FFN}}=0.0011$、Cos 0.9979、KL 0.0022、PPL 4.7389（原 4.7465）、Top1 98.34%** | `/opt/data/private/cortex_workspace/runs/route_a_qwen25_3b_l1_4_v1`（**浅层最小功能表达 + 闭式校准首战告捷**） |

## Phase 2：中深层最小功能表达压缩对比（待执行）

| Run Name | 基座模型 | 方法与目标层 | FFN 压缩率 | PPL / Logits KL | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| *(待 Phase 2A 完成后归档)* | - | - | - | - | - |
