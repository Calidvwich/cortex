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
