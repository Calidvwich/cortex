# 当前研究状态（ACTIVE_VERSION）

> 原则：每次结构手术、合并策略或蒸馏改动均建立独立 `RUN_NAME` 与配置，不覆盖旧检查点与诊断产物；验证集选型，测试集仅报告冻结结果，负结果同样归档。

## 当前阶段

- **阶段**：Phase 1 已完成 → 准备进入 **Phase 2（最小功能表达实验）**
- **主攻基座**：**Qwen2.5-3B-Instruct**（36 层，$d_{\text{ff}}=11008$，浅层稀疏/低秩与中段冗余平台显著大于 1.5B）
- **对照组基座**：Qwen2.5-1.5B-Instruct（28 层，$d_{\text{ff}}=8960$）
- **已验证硬件与环境**：
  - 远程：PlatforMax **RTX 4090 24GB**，`pytorch 2.3.0-conda-cuda12.1-cudnn8-ubuntu22.04`，独立工作目录 `/opt/data/private/cortex_workspace`，持久化环境 `venv_cortex`（`transformers==4.49.0`、`numpy==1.26.4`、`git`、`libgl1`）
  - 本地：RTX 4060 Laptop 8GB VRAM（负责开发、单元测试与 Phase 3 Cortex 端到端实测）

## Phase 1 关键结论（已锁定）

1. **3B 远优于 1.5B 作为压缩与拆分底座**：3B 全网 `ffn_dead_ratio` 达 **11.66%**（1.5B 仅 0.23%），其中 `Layer 1–2` 高达 90%–98% 且 `down_proj` 静态低秩（`r90` 仅占 35%–46%）；`Layer 5–8` 呈现明显的浅层领域分化（`single_domain_ratio` 4.9%–6.1%）。
2. **明确的分层异构手术分区（3B）**：
   - **绝对保护层**：`Layer 0`（cosine 0.052）、`Layer 30`（后段推理突刺层，rel residual 0.713）、`Layer 35`（末层 cosine 0.813）。
   - **浅层稀疏低秩区**：`Layer 1–7`（适合结构化通道裁剪、领域切片与低秩压缩）。
   - **中段高冗余平台**：`Layer 17–25`（连续 9 层 cosine 0.952–0.969，`Layer 21` 达 0.9691）及 `Layer 34`（0.9612），适合激活感知的近似等价神经元合并 + 闭式校准、ASVD 与跨层共享基底。

## 下一步里程碑（Phase 2）

1. 实现 **Phase 2A**：在 3B 上正面对比「幅值剪枝 vs 近似等价神经元合并 + 闭式岭回归校准 vs 激活加权低秩重构（ASVD）」（同等 FFN 压缩率 20% / 35% / 50%，评测 PPL、Logits KL、JSON 合规率）。
2. 实现 **Phase 2B**：基于已采集的 `neuron_domain_profile.npz`，用相对能量占比 / Z-score 测绘四领域（`intent_json / math / coding / verify`）共享骨架与专有神经元切片。
3. 验证 **Phase 3** 原型：本地 RTX 4060 8GB 运行 `Cortex + Math/Coding Super Agent + JSON 黑板 + Python 沙箱`。
