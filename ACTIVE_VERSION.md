# 当前研究状态（ACTIVE_VERSION）

> 原则：每次结构手术、合并策略或蒸馏改动均建立独立 `RUN_NAME` 与配置，不覆盖旧检查点与诊断产物；验证集选型，测试集仅报告冻结结果，负结果同样归档。

## 当前阶段

- **阶段**：Phase 0（工程骨架与远程/本地协作流初始化）
- **基座候选**：Qwen2.5-1.5B-Instruct（主实验床）/ Qwen2.5-3B-Instruct（进阶验证）
- **硬件分工**：
  - 远程：PlatforMax GPU（全精度激活采集、冗余诊断、神经元合并/重构、蒸馏与导出）
  - 本地：RTX 4060 Laptop 8GB VRAM（Cortex + Super Agent 端到端闭环与显存/延迟验收）

## 下一步里程碑

1. 在 PlatforMax 配置远程环境并拉取 Qwen2.5 基座模型至 `/opt/data/private/models/`。
2. 跑通 `scripts/remote/remote_smoke_test.sh`，确认 CUDA、模型加载与 SwiGLU hook 正常。
3. 跑通 **Phase 1**：`scripts/remote/remote_run_phase1.sh`，获取层间冗余度曲线与 4 领域（`intent_json` / `math` / `coding` / `verify`）SwiGLU 神经元激活热力图，并将结果摘要归档至 `RESULTS_ARCHIVE.md`。
