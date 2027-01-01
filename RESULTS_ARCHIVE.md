# 实验结果归档（RESULTS_ARCHIVE）

用于记录冻结后的基线测试、冗余诊断、结构化压缩对比及端到端 Cortex 验收结果（正结果与负结果均保留）。

## Phase 1 至 Exp-05 冗余诊断、功能消融与预算扫描

| Run Name | 基座模型 | 运行环境 | 关键指标 / 发现 | 产物路径 / 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `phase1_qwen25_1p5b_probe_v1` | Qwen2.5-1.5B-Instruct (28L, $d_{\text{ff}}=8960$) | PlatforMax RTX 4090 24GB (`bf16`, 7.28s) | `dead=0.23%`, `shared=98.31%`, `single_domain=0.28%`; Top-5 高余弦层 `[25, 16, 15, 14, 26]` (最高 0.9627); `down_proj` 静态近满秩 (`r90≈70–77%`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_1p5b_probe_v1`（1.5B 已被压得较紧，留作对照组） |
| `phase1_qwen25_3b_probe_v1` | Qwen2.5-3B-Instruct (36L, $d_{\text{ff}}=11008$) | PlatforMax RTX 4090 24GB (`bf16`, 37.07s) | `dead=11.66%` (**50×**), `shared=84.62%`, `single_domain=1.01%` (**3.6×**); `Layer 1–2` 稀疏 90%–98% 且 `r90` 仅 35%–46%; 中段平台 `Layer 17–25` (最高 `Layer 21` cosine 0.9691); 关键突刺保护层 `Layer 30` (`rel_delta=0.713`) | `/opt/data/private/cortex_workspace/runs/phase1_qwen25_3b_probe_v1`（**选定为 Phase 2 主攻基座**） |
| `phase1_5_qwen25_3b_si_probe_v1` | Qwen2.5-3B-Instruct (8 领域, 尺度不变) | PlatforMax RTX 4090 24GB (`bf16`, 15.56s) | `si_dead=9.78%`（81.38% 集中于 L1–4），`si_cond_shared=99.63%`，`si_single_domain=0.028%`；L1–2 `down_col_norm_mean` 仅 0.23/0.37 排除尺度假象 | `/opt/data/private/cortex_workspace/runs/phase1_5_qwen25_3b_si_probe_v1` |
| `route_a_qwen25_3b_l1_4_v1` | Qwen2.5-3B-Instruct (`Layer 1–4` A0–A6 消融) | PlatforMax RTX 4090 24GB (`bf16`, 43.8s) | L1–4 砍除 **72.17%** FFN（全网 FFN 8.02%）：`A1_random` 崩溃（Held KL 0.463 / Top1 77.8%）；**`A6_rms_ridge_cal`** 在未见留出任务上达 **Held $E_{\text{FFN}}=0.0011$、Cos 0.9979、KL 0.0022、PPL 4.7389（原 4.7465）、Top1 98.34%** | `/opt/data/private/cortex_workspace/runs/route_a_qwen25_3b_l1_4_v1`（**浅层最小功能表达 + 闭式校准首战告捷**） |
| `exp05_3b_v1` | Qwen2.5-3B-Instruct（Layer 1–4，127 条记录） | PlatforMax RTX 4090 24GB（BF16） | 合计屏蔽 72.17% 时，A9（随机 + Ridge，5 种子）平均 FFN 误差 43.38、KL 2.3348、Top-1 53.44%。A6 的 KL 为 0.00219，低于 A7 的 0.00390 和 A8 的 0.00391，与 A10 的 0.00223 接近。A6 按 K99 分配在 60%–86% 各测点领先，等宽在 90%–95% 领先（KL、Top-1）。 | `/opt/data/private/cortex_workspace/runs/exp05_3b_v1` |

### Exp-05 证据范围

- 固定预算实际保留 1533 / 1905 / 4104 / 4712 个通道。原始 K99 的 L4 为 4711，总预算取整后多 1 个。四层原始 K99 的峰值保护新增数均为 0。已根据远程终端输出复算 16 组宽度。
- 五种子 A1/A9 的掩码全部配对。2026 回归 KL 由 0.219434 降至 0.186610，其余四组升高。后四组的校准和回归相对平方误差均在 L3 首次超过 1。L2 有效正则差异提示激活覆盖不同，尚不能归因于单个通道或数值失稳。
- A6 回归 KL 为 0.002190，A10 为 0.002225。10 条题上共审阅 30 段独立续写，7 题三组均未展示完整答案。A6 的 98.46% 为固定轨迹预测一致率，独立任务正确率未定。BF16 理论节省约 372.4 MiB，设备峰值显存待测。
- 86% 时 K99 的 L1 仅保留 771 个通道仍领先，90% 时保留 551 个，等宽反超。各层最低宽度未定。此次复核依据固定预算和 A6 扫描的终端摘录，未核验其他预算的随机组。


## Phase 2：中深层最小功能表达压缩对比

| Run Name | 基座模型 | 方法与目标层 | FFN 压缩率 | Reg KL / Top-1 / 发现 | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `exp06_midlayer_3b_v1` | Qwen2.5-3B-Instruct（BF16，聊天模板，159.24 秒） | 谱分析 L2/6/11/21/22，五方法比较 L6、L11、L21、L21+22 | 20% / 35% / 50%（模拟） | L2 通道 3189 占激活迹 99.80%。M1 在 L6@35% 的 KL 为 0.00787、Top-1 为 97.35%，L21@35% 为 0.01384、96.02%，L11@35% 为 0.02090、94.13%。L21+22@20% 为 0.01500、94.51%。M1 对 M2b 的 KL 为 9 胜、1 平、2 负。 | `/opt/data/private/cortex_workspace/runs/exp06_midlayer_3b_v1` |
| `exp07_fullrank_3b_v1` *(Part 3 完成)* | Qwen2.5-3B-Instruct（BF16，Exp-05 原协议） | `ch3189_swap`（5 种子等宽换入/换出 `L2 ch 3189`，对比重算与固定 `eff_lambda`） | 72.17%（L1–4） | **5/5 因果证实 `L2 ch 3189` 本身为主因**：2026 换出即崩（KL `0.186→6.856` 重算 / `1.323` 固定正则）；2027–2030 换入即救（KL `1.22–6.02 → 0.176–0.280` 重算 / `0.195–0.286` 固定原极小正则，Top-1 恢复至 `82.3%–86.4%`） | `/opt/data/private/cortex_workspace/runs/exp07_fullrank_3b_v1` |
| `exp07_fullrank_3b_v2_curve` | Qwen2.5-3B-Instruct（BF16，V2 Validation 48 题，流式 $O(1)$ 零 OOM） | `sample_curve`（3k→12k→30k→60k 嵌套 token，`L06 / L21 / L22 / L21+22`，`M1` vs `M3_orig` vs `M3_coupled`） | 20% / 35% | **满秩 60k 下 `M1_rms_ridge` 7/7 全面胜出**：`L06@35%` KL `0.00553`/Top-1 `98.63%`，`L21@35%` KL `0.02508`/Top-1 `96.75%`，`L22@35%` KL `0.03046`/Top-1 `96.30%`；`M1` 在 12k 现双下降峰后于 60k 显著收敛；`L21+22` 联合 KL 与单层之和近似严格可加（20% `0.03093` vs `0.03243`） | `/opt/data/private/cortex_workspace/runs/exp07_fullrank_3b_v2_curve`（**确立 `M1_rms_ridge` 为全模型统一主线**） |
| `exp07_fullrank_3b_v2_sweep` | Qwen2.5-3B-Instruct（BF16，V2 Validation 48 题，60k Tokens） | `lambda_sweep`（`L21@35%`：`M1` `ridge_lambda ∈ [1e-4, 1.0]`，`M3_coupled` `damp ∈ [1e-5, 1e-2]`） | 35% | **`M1` 在 `ridge_lambda=0.1` 达最优**：`E_FFN` 再降 10.9%（`0.0852→0.0759`）、`KL` 再降 9.8%（`0.02508→0.02262`）、`Top-1=96.79%`；`M3_coupled` 最优 `damp=0.01` 仍为 `KL=0.04176`（差近 2×） | `/opt/data/private/cortex_workspace/runs/exp07_fullrank_3b_v2_sweep`（**Exp-08 锁定 `--ridge-lambda 0.1`**） |
| `exp08_3b_atlas_lam01` | Qwen2.5-3B-Instruct（BF16，40,051 校准 Tokens，`λ=0.1`，V2 Val 48 + Held-out 60 题自由生成） | 36 层全扫描（180 组单层）+ 贪心边际 KL 全网异构调度（非顺序独立校准） | 全网 FFN 20.14% / 30.14% / 40.42% / 50.00% | **零微调 20.14%（13 层，理论省 ~934 MiB）**：`val_kl=0.1154`，`val_ppl=10.858`，`Top-1=91.15%`，**Held-out GSM8K `77.27%`（A0 `86.36%`）、MCQ `55.26%`（反超 A0 `52.63%`）**；30%–50% 独立校准下 KL 升至 `0.270–0.536`；锁定全网 6 个巨幅离群通道（`L2:3189 / L3:9918 / L4:5805 / L30:7496 / L35:8468 / L1:4987`），`L35/L34/L30` 最敏感 | `/opt/data/private/cortex_workspace/runs/exp08_3b_atlas_lam01`（**1.5B 对照 `exp08_1p5b_atlas_lam01` 未完成**） |

### Exp-06 证据范围

- 28 条提示共 3111 个校准 Token，10 条固定回归提示。表中 Top-1 衡量给定 A0 轨迹的预测一致率。与 Exp-05 提示词格式不同，不能直接横比 PPL。M0 / M3 的配对 KL 比值为 5.78–11.55。回写稠密矩阵或置零未产生可验收的实际显存节省。
- 按 Exp-05 的代码和种子复算，L2 通道 3189 仅在 2026 的 A1/A9 掩码中保留。该种子也改变了其他通道，仍需固定其余条件做等宽交换。尚未直接读取远程索引和 Exp-06 原始文件。
- L21 仅与 L11 做了单层对照，另有 L6 过渡层。缺少 L22 单层，联合实验不能识别层间交互。M1 的拟合与回归差距需通过独立验证集、样本量曲线和正则对照确认。
