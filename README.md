# Qwen 2.5 模块化拆分与最小功能表达探索（Cortex）

本项目基于 **Qwen 2.5** 探索如何将单体大型语言模型（LLM）拆分为多个协作模块：通过寻找神经网络的**最小功能表达形式（Minimal Functional Representation）**——而非简单的参数清零——将智能从单一大型网络中解耦，结合**专业小模型、动态调度、共享语义、外部记忆与分层计算**，在有限硬件资源（如 8GB 显存消费级 GPU）下实现尽可能强大的综合智能。

---

## 一、核心研究方向

围绕 Qwen 2.5 架构（SwiGLU FFN、GQA、RMSNorm），重点研究以下 8 个课题：

1. **参数冗余分析**：结合前向激活分布、权重奇异值谱、层间余弦/KL 敏感度与分领域神经元激活画像，定位公共骨架与领域冗余。
2. **等价神经元检测**：在给定任务/数据分布下，识别功能高度相关的 SwiGLU 神经元通道。
3. **近似等价神经元合并**：对高相关神经元进行吸收合并，并结合闭式最小二乘校准输出投影，减少无训练压缩的精度损失。
4. **神经元组合重构**：在激活加权空间中通过低秩分解（如 ASVD）与功能基底重构，探索更紧凑的最小功能表达。
5. **FFN 结构化压缩**：针对占 Qwen 2.5 参数大头的 SwiGLU 中间维度做结构化缩减，实现真实的显存下降与推理加速。
6. **跨层参数共享**：探索层间冗余消除，以及“共享语义骨架 + 层特异/模块特异低秩增量”的参数共享范式。
7. **自适应量化**：基于敏感度与冗余图谱实施混合精度量化（核心骨架与控制单元保留较高精度，非核心 FFN 进一步量化）。
8. **模型能力回归测试**：建立覆盖 PPL、Logits KL 散度、JSON 结构合规率及专项任务（数学、代码、指令遵循）的轻量回归基准。

---

## 二、目标拆分架构：Cortex + Super Agent

在找到单模型的最小功能表达后，进一步将其拆分为**共享语义骨架 + 专业 Super Agent 协作系统**。

- **Cortex（核心控制单元）**：负责任务状态管理、路由决策与多模块调度（结合确定性状态机与轻量语义路由）。
- **Super Agent（专业功能单元）**：对 Cortex 封装为独立的大型功能单元；每个 Super Agent 本身是一个基于 Qwen 2.5 压缩/雕刻而成的 **Mini 模型**，并可按需调用轻量工具 Agent（如 Python 沙箱、SymPy、检索器等）。
- **结构化通信与外部记忆**：模块间通过格式化的 JSON 临时文件 / 共享黑板（Shared Blackboard）交换中间状态，避免长链路上下文丢失。

### 典型场景示例：数学问题 → Python 解答

```text
用户输入（数学问题 + 要求用 Python 解答）
   │
   ▼
[Intent / LLM 模块] ──► 分析需求，输出格式化 JSON
   │
   ▼
[Cortex 核心控制单元] ◄─────────────────────────────┐
   │                                                │
   ├─► 调度 [Math Super Agent]（数学建模与抽象）     │ JSON 状态流转
   │        └─ 可调用轻量符号/公式验算 Agent         │ （共享黑板）
   │                                                │
   ├─► 调度 [Coding Super Agent]（Python 实现）      │
   │        └─ 可调用轻量 Python 沙箱执行 Agent      │
   │                                                │
   └─► 按需调度 [Verify / Search Super Agent] ───────┘
            └─ 核查结果与外部检索
```

---

## 三、开发与验证分工：远程重算 + 本地 8GB 实测

- **远程 GPU 环境（PlatforMax，建议 ≥16GB VRAM）**：
  - 持久化缓存 Qwen 2.5 基座模型；
  - 执行全精度（BF16/FP16）前向激活采集、参数冗余诊断、神经元合并/低秩重构、轻量蒸馏与混合精度导出；
  - 跑单模块能力回归，达标后打包轻量产物（含 `.sha256` 校验）回传本地。
- **本地主机（RTX 4060 Laptop 8GB VRAM）**：
  - 负责代码开发、轻量单元测试、远程代码包打包；
  - 拉回远程导出的共享骨架与专业 Super Agent 切片，实测 **Cortex 多跳协作、Python 沙箱验证、真实显存峰值与切换延迟**。

详细远程操作见 [REMOTE_WORKFLOW.md](REMOTE_WORKFLOW.md)，当前实验状态见 [ACTIVE_VERSION.md](ACTIVE_VERSION.md)。

---

## 四、仓库结构

```text
.
├── configs/                 # 实验与模型配置（远程/本地分离）
├── data/
│   └── probes/              # 轻量多领域探针样本（intent_json / math / coding / verify）
├── experiments/             # 各版本独立实验记录与专用脚本（禁止覆盖旧结果）
├── scripts/
│   ├── local/               # 本地打包远程 bundle、下载校验与本机验收脚本
│   └── remote/              # PlatforMax 环境自检、smoke test 与正式分析/训练入口
├── src/
│   ├── analysis/            # 参数冗余分析、层间余弦/残差、SwiGLU 领域激活画像
│   ├── compression/         # 等价合并、ASVD/低秩重构、FFN 压缩、共享骨架与量化（Phase 2）
│   ├── cortex/              # 共享黑板（JSON 状态协议）与 Cortex 编排骨架（Phase 3）
│   └── eval/                # 模型能力回归测试（PPL / KL / JSON 合规率 / 专项探针）
├── tests/                   # 本机无 GPU 即可运行的轻量单元测试
├── ACTIVE_VERSION.md        # 当前基线与在研版本状态
├── REMOTE_WORKFLOW.md       # PlatforMax 远程环境配置与传输操作清单
├── RESULTS_ARCHIVE.md       # 冻结测试结果与正/负结论归档
├── requirements-local.txt   # 本地开发与 8GB 推理测试依赖
└── requirements-remote.txt  # 远程分析、蒸馏与量化依赖
```

---

## 五、阶段规划（Roadmap）

- **Phase 0（当前）**：工程骨架、远程/本地协作流、Smoke Test 与回归基线。
- **Phase 1**：全景冗余诊断与四领域（Intent / Math / Coding / Verify）SwiGLU 神经元激活测绘。
- **Phase 2**：最小功能表达实验（剪枝 vs 合并校准 vs 激活加权低秩重构、共享骨架、自适应量化）。
- **Phase 3**：Cortex + Super Agent 本地 8GB 端到端闭环（数学问题 → Python 解答与沙箱验算）。
