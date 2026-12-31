# PlatforMax 远程环境与本地协作清单

本项目采用 **「PlatforMax 远程重算（分析/压缩/蒸馏） + 本地 RTX 4060 8GB 实测（Cortex 端到端验收）」** 的协作方式。

> **注意**：平台分配的容器名、SSH 地址/端口、GPU、镜像及 Python 路径都可能随任务变化。每次新开任务均以**当前任务详情页**和实际终端检查结果为准。

---

## 1. 远程持久化目录约定

为避免与 PlatforMax 私有数据中其他项目冲突，本项目统一隔离在 `/opt/data/private/cortex_workspace/`（通过 `export REMOTE_ROOT=/opt/data/private/cortex_workspace` 指定）：

```text
/opt/data/private/cortex_workspace/
├── project/                 # 代码与配置（git clone 或本地 bundle 解压）
├── venv_cortex/             # 持久化虚拟环境（--system-site-packages 继承镜像 PyTorch+CUDA）
├── models/                  # 持久化缓存 Qwen2.5 基座权重（切勿放进代码 zip）
│   ├── Qwen2.5-1.5B-Instruct/
│   └── Qwen2.5-3B-Instruct/
└── runs/                    # 每次实验独立输出目录，禁止覆盖旧结果
    └── <run_name>/
        ├── summary.json
        ├── layer_redundancy.csv
        ├── neuron_domain_profile.npz
        └── resolved_config.yaml
```

> `/opt/data/private` 是持久化目录。**不要**把模型权重、实验日志或检查点只放在 `/root` 或 `/tmp`。
>
> **实测镜像踩坑备忘**（`pytorch: 2.3.0-conda-cuda12.1-cudnn8-ubuntu22.04` + RTX 4090）：
> 1. 镜像默认无 `git` 且自带 `cv2` 缺少 `libGL.so.1`：`apt-get update && apt-get install -y git git-lfs libgl1 libglib2.0-0`；
> 2. PyTorch 2.3.0 需锁定 `transformers<4.50.0`、`huggingface-hub<1.0.0`、`numpy<2.0.0`（已在 `requirements-remote.txt` 中锁定）。

---

## 2. 远程环境配置与拉取 Qwen2.5 模型

创建 GPU 交互式 Terminal（建议：单卡 ≥16GB VRAM、8 核 CPU、32GB 内存、8GB 共享内存，PyTorch + CUDA 12.1+ 镜像）后，先做环境自检：

```bash
hostname
pwd
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv
command -v python3
command -v /opt/conda/bin/python
```

### 2.1 克隆代码或解压本地 Bundle

方式 A（远程可访问 GitHub 时直接 clone）：
```bash
cd /opt/data/private
git clone https://github.com/Calidvwich/cortex.git project
```

方式 B（通过 FileZilla 端口 21 上传本地 `scripts/local/pack_remote_bundle.ps1` 生成的 zip + `.sha256`）：
```bash
cd /opt/data/private
sha256sum -c cortex-remote-bundle.zip.sha256
mkdir -p project
/opt/conda/bin/python -m zipfile -e cortex-remote-bundle.zip project
```

### 2.2 在远程拉取 Qwen2.5 基座模型到 `/opt/data/private/models`

根据远程网络情况二选一（以 `Qwen2.5-1.5B-Instruct` 为例，若用 3B 替换名称即可）：

- **Hugging Face（或 HF 镜像）**：
```bash
mkdir -p /opt/data/private/models
export HF_ENDPOINT=https://hf-mirror.com   # 若直连超时可开启镜像
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir /opt/data/private/models/Qwen2.5-1.5B-Instruct
```

- **ModelScope（国内环境推荐，速度快）**：
```bash
mkdir -p /opt/data/private/models
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct \
  --local_dir /opt/data/private/models/Qwen2.5-1.5B-Instruct
```

- **Git LFS（若已安装 git-lfs）**：
```bash
cd /opt/data/private/models
git lfs install
git clone https://www.modelscope.cn/Qwen/Qwen2.5-1.5B-Instruct.git
```

### 2.3 安装依赖

优先检查 `/opt/conda/bin/python` 是否已有 `torch`、`transformers`、`accelerate`、`safetensors`：

```bash
PY=/opt/conda/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
cd /opt/data/private/project
"$PY" -m pip install --user -r requirements-remote.txt
```

若容器重启后 `--user` 目录不持久化，可安装到 `/opt/data/private/pydeps`：
```bash
"$PY" -m pip install --target /opt/data/private/pydeps -r requirements-remote.txt
```
脚本 `scripts/remote/*.sh` 会自动探测 `/opt/data/private/pydeps` 并加入 `PYTHONPATH`。

---

## 3. 先跑 Smoke Test，再跑正式分析/训练

在远程进入项目目录后，**每次更换镜像、模型路径或大幅改代码后，先跑 Smoke Test**：

```bash
cd /opt/data/private/project
chmod +x scripts/remote/*.sh
MODEL_DIR=/opt/data/private/models/Qwen2.5-1.5B-Instruct \
  bash scripts/remote/remote_smoke_test.sh
```

Smoke Test 通过后，运行 **Phase 1 参数冗余与四领域神经元激活画像**：

```bash
MODEL_DIR=/opt/data/private/models/Qwen2.5-1.5B-Instruct \
RUN_NAME=phase1_qwen25_1p5b_probe_v1 \
  bash scripts/remote/remote_run_phase1.sh
```

如需脱离 SSH 在当前运行容器中后台执行：
```bash
RUN_NAME=phase1_qwen25_1p5b_probe_v1
nohup env MODEL_DIR=/opt/data/private/models/Qwen2.5-1.5B-Instruct RUN_NAME="$RUN_NAME" \
  bash scripts/remote/remote_run_phase1.sh \
  > "/opt/data/private/runs/${RUN_NAME}.console.log" 2>&1 < /dev/null &
echo "PID=$!"
```

---

<a id="exp05"></a>

### Exp-05 配对校准对照与压缩临界点扫描

在包含新版代码的远程项目根目录执行。默认使用 `/opt/data/private/cortex_workspace` 下的 `venv_cortex/bin/python`、`models/Qwen2.5-3B-Instruct` 和 `runs/`。按需设置 `REMOTE_ROOT`、`PYTHON_BIN`、`MODEL_DIR`、`RUNS_ROOT` 或 `CONFIG_PATH`。脚本只读取本地模型文件，不下载权重。

```bash
cd /opt/data/private/cortex_workspace/project
bash scripts/remote/remote_run_exp05.sh --dry-run
bash scripts/remote/remote_run_exp05.sh
```

预检只读配置和数据，应显示 28 条校准题、10 条回归题、127 条计划记录。正式运行默认按时间生成新目录，已有目录拒绝覆盖。也可以仅运行一个部分，每次使用不同运行名。

```bash
RUN_NAME=exp05_fixed_v1 bash scripts/remote/remote_run_exp05.sh --part fixed
RUN_NAME=exp05_scan_v1 bash scripts/remote/remote_run_exp05.sh --part scan
```

**固定预算**使用 [Exp-05 配置](configs/exp05_3b.yaml) 中的 72.17% 屏蔽率。按校准集测得的每层一阶累计贡献 K99 比例分配四层保留总数，取整后合计保留 12,254 个通道。该锚点匹配 Exp-04 公布的百分比，精确逐层宽度以本次 JSON 为准。

| 对照 | 固定条件 | 比较内容 |
|---|---|---|
| A1 / A9 | 每个种子共用相同随机索引 | 直接屏蔽 / 岭回归 |
| A6 / A7 / A8 | 相同层宽与岭回归规则 | 尺度不变 RMS / 平均绝对激活 / 尺度不变均值 |
| A6 / A10 | 相同 RMS 索引、A0 目标与原始权重参照 | A0 输入并行拟合 / 按 1→4 顺序重新采集前层更新后的输入，校准一轮 |

**扫描**覆盖 60%、72.17%、78%、82%、86%、90%、93%、95%。每档以相同保留总数比较 K99 比例和四层等比例。每种分配运行 A4（RMS 直接屏蔽）、A6 和 5 个种子的 A9。各层使用同一随机排列的前缀，便于跨预算比较。扫描只计算回归集的固定轨迹指标。完整运行中相同方法、种子和层宽复用已算结果，标记为 `reused_from`。

**读数与产物**均位于各自的运行目录中。

- `exp05_summary.json` 记录 K99、各层 `kept_indices`、`eff_lambda`、逐层 `per_layer` 误差与余弦。`extra_max_channels` 按每层当前宽度统计峰值前 1% 中未入 RMS 前 k 的数量，供检查 A5 相对 A4 会额外保留多少通道，不改变实际预算。另存 `k99_extra_max_channels` 用于核对未经预算调整的原始 K99 宽度。
- `calibration` 和 `regression` 指标在提示词与 A0 最多 32 Token 的续写上计算。固定预算的 A0 和各候选还会从相同原始提示词分别贪心生成最多 128 Token，输出保存在 `independent_outputs`。需另行按题评分。原 10 条留出题已用于选型，只作为回归集。
- `exp05_comparison.csv` 列出逐次回归指标，`exp05_aggregate.csv` 给出均值、样本标准差和最差值。单次测量的标准差留空。`exp05_progress.jsonl` 按完成顺序追加明细，`resolved_config.json` 保存运行配置和依赖版本。
- 本轮仅对 `down_proj` 可逆屏蔽与校准，不导出裁剪权重。每个候选结束后恢复 A0。实际运行时间取决于生成长度和硬件，预检不估计耗时。

## 4. 回传最小产物到本地测试

远程完成后，只打包当前实验的诊断报告或压缩切片（不传庞大原始基座）：

```bash
RUN_NAME=phase1_qwen25_1p5b_probe_v1
TAR="/opt/data/private/runs/${RUN_NAME}.tar"
test ! -e "$TAR" && tar -C /opt/data/private/runs -cf "$TAR" "$RUN_NAME"
sha256sum "$TAR" > "${TAR}.sha256"
cat "${TAR}.sha256"
```

在本地 PowerShell 通过本次任务的 SSH 端口拉回并校验：
```powershell
$sshHost = Read-Host '本次任务 SSH 主机'
$sshPort = [int](Read-Host '本次任务 SSH 端口')
$sshUser = Read-Host '本次任务 SSH 用户'
$runName = Read-Host '远程运行名 (RUN_NAME)'
New-Item -ItemType Directory -Force -Path "e:\Qwen\outputs\remote_runs" | Out-Null
scp -P $sshPort "${sshUser}@${sshHost}:/opt/data/private/runs/${runName}.tar" "e:\Qwen\outputs\remote_runs\${runName}.tar"
Get-FileHash -Algorithm SHA256 "e:\Qwen\outputs\remote_runs\${runName}.tar"
```
