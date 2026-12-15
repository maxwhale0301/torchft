# Ascend 910B 上的 TorchFT Step 快恢实验手册

2026-12-15 · Codex · 单机 8 卡 · 同步恢复与弹性归队

**先取得无故障基线，再验证恢复，最后测时。** 从[环境准备](#setup)开始，在同一 Bash 会话中执行。脚本都在本文末尾，准备步骤会提取到本次实验目录，训练仓和 TorchFT 安装目录无需修改。本文是一份待执行的验收方案，表格中的数字是目标或建议实验规模。

- **第一轮**运行 [P0-05 / P0-06](#train) 的 `tp2_ep4`，跑通 2×4 卡同步、两种弹性故障和 [P0-03 双卡 D2D](#pair)。这里会实际运行 NPU 计算和 HCCL，训练异常由软件触发。
- **第二轮**在独占测试机上执行 [P0-01 / P0-02](#device)，再用平台事件验证 [P0-04](#uce)。没有实卡故障回执时保留“未测”。缺席 collective、Python 异常、模拟 ECC 回调和真实 UCE 分开记账。
- **第三轮**复测[时延](#time)、[稳态开销与长期训练](#perf)，补齐[负例和跨轮正确性](#negative)，按[报告模板](#result)给出分项结论。任何阶段遇到残留任务、卡未恢复或陈旧通信域，先保留现场，完成设备检查后再复用该卡。

## 1. 实验索引

| 编号 | 上机要回答的问题 | 关键证据与通过条件 |
|---|---|---|
| P0-01 | 单卡未参与 HCCL 或真实卡死后，同组其他卡能否及时退出阻塞 | 逐 rank 的入队、通知、打断、退出、旧轮汇聚时间。区分通信打断与外部清进程 |
| P0-02 | `stop_device`、`restart_device` 及全部实际通信域能否恢复 | 原 PID、设备返回值、旧操作排空、域清单逐项匹配、数值探针和后续多步训练 |
| P0-03 | 真实 NPU D2D 是否写回既有显存且数据完整 | 对象与地址不变、每个字节和相邻区间、别名去重、尾块、错包拒绝及真实模型分片 |
| P0-04 | 真实 UCE 能否正确上报、分级、修复并清除 unsafe 状态 | 同次事件关联、修复回执、保持跟踪、完整覆盖、剩余存活分配核验、不可修复分支 |
| P0-05 | DeepSeek-V4 Flash 故障前后是否数值一致 | 相同 DCP 起点按 step / rank 比较样本、权重、优化器、学习率、RNG、token、loss 与梯度范数 |
| P0-06 | Elastic 缩容与归队期间 HCCL 成员、通信及训练是否正确 | 物理 rank 与逻辑成员表、幸存组独立提交、最新版本 D2D、归队后首次共同提交 |
| P0-07 | 证书丢回复、旧轮迟到、恢复二次失败或无源时能否避免错误提交 | 每版只更新一次，污染组不供源，未完成恢复不发成功确认，不确定时退出 |
| P0-08 | 恢复后能否重新从磁盘启动，且不影响其他导入和旧训练路径 | 全局与分副本 DCP、下一批和下一步比对。普通配方、旧 TorchFT、默认同步各自独立 |
| P1-01 | T0–T5 和同步恢复 30 秒目标 | 单故障实测、最慢 rank、服务端双侧到达、适用域与超时分母 |
| P1-02 | 正常训练损耗、峰值显存、D2D 有效带宽 | 同负载对照，区分授权、整步、链路载荷、恢复与确认 |
| P1-03 | 连续故障、长跑和训练收敛性 | 原进程内多次恢复、长尾、资源增长、丢样/重样、有效 token 对齐的损失及评估曲线 |
| P1-04 | 拓扑放大、慢组及 I/O 干扰是否改变结论 | 混合并行、三副本、加载进程、DCP 写盘及慢成员分别对照 |

`S_K` 表示已发布的第 K 步状态，`K+1` 是候选步。A/B 是副本，副本内 rank 从 0 编号。默认 A 用可见卡列表前四张、B 用后四张，A0 与 B0 的分片相对应。卡号以每次 `launch.json` 和设备映射为准。

```mermaid
flowchart TD
    S["查证原轮结果"] --> X{"候选步 K+1 是否已授权"}
    X -->|"未授权"| R["从 S_K 继续，候选步需重试"]
    X -->|"已授权"| C["授权步只更新一次，以 S_K+1 前滚"]
    X -->|"结论未知"| E["退出并交由外部重启"]
    R --> M{"参与集合"}
    C --> M
    M -->|"保持全员"| W["按需补齐分片，全员确认同一版本"]
    M -->|"弹性且准许离组"| H["健康组独立提交，故障组修复"]
    H --> D["READY 后在提交边界选源，传最新 S_M"]
    D --> W
    W --> V["检查恢复版本之后第一次有效提交"]
```

<a id="setup"></a>
## 2. 准备环境并提取脚本

### 2.1 对齐两仓

使用独占 910B 机器、独立的 Python 3.12 环境、Rust stable、Cargo、`protoc`。加载实验机匹配的固件、驱动、CANN、HCCL、torch_npu 和算子包，确认能找到 `cann_ops_transformer`。训练依赖按配套 `requirements.txt` 安装，参考组合是 PyTorch 2.14.0、torch_npu 2.14.0、TorchTitan 0.3.0、triton-ascend 3.2.1。

首次运行从下列两个来源选一个准备训练仓。已有本文所在的 TorchFT 工作树时可设置 `TORCHFT_SRC` 为其绝对路径。已有完整工作树时先设 `TITAN_SRC` 为绝对路径。使用离线包时先设 `V4_ARCHIVE` 为 `torchft-step-recovery-910b-v4.tar.gz` 的绝对路径。旧训练仓 `add5f15` 有弹性入口，尚缺本手册依赖的部分计时与复位逻辑。以下命令对齐到 `3de43c9`。TorchFT 从本文所在新分支构建，包含 `f6a3045` 的协议实现。保留完整 Git 历史以校验祖先。

```bash
set -euo pipefail
export OUT="$(mktemp -d "${LAB_DISK:-$PWD}/step-910b-XXXXXXXX")"
printf '本轮证据目录 %s\n' "$OUT"
export TORCHFT_SRC="${TORCHFT_SRC:-$OUT/torchft}"
if [[ ! -d "$TORCHFT_SRC" ]]; then
    git clone --single-branch -b docs/ascend-910b-step-recovery-validation \
        https://github.com/maxwhale0301/torchft.git "$TORCHFT_SRC"
fi
if [[ -z "${TITAN_SRC:-}" ]]; then
    export TITAN_SRC="$OUT/torchtitan-npu"
    printf '%s  %s\n' daf3b4b46a140993208fe2e3b4839a550374e2ef5dba99d5da82ba201318d263 \
        "${V4_ARCHIVE:?请指定 v4 包或 TITAN_SRC}" | sha256sum -c -
    tar -xzf "$V4_ARCHIVE" -C "$OUT" torchft-step-recovery-910b/torchtitan-npu.bundle
    git clone --single-branch -b feat/torchft-l0-step-recovery \
        "$OUT/torchft-step-recovery-910b/torchtitan-npu.bundle" "$TITAN_SRC"
fi
export TITAN_SRC
git -C "$TORCHFT_SRC" merge-base --is-ancestor f6a3045e4267fc641102d8c0ee3e53d2ae6148dc HEAD
git -C "$TITAN_SRC" merge-base --is-ancestor 3de43c9e1f683bfa16ce804e7764e89e714a781a HEAD
for src in "$TORCHFT_SRC" "$TITAN_SRC"; do
    git -C "$src" log -1 --format='%H %ci %s'
    git -C "$src" status --short
done | tee "$OUT/revisions.txt"
cd "$TITAN_SRC"
test -s tests/assets/c4_test/data.json
test -s tests/assets/deepseek_v3/tokenizer.json
test -s tests/integration_tests/step_recovery_elastic.py
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python --version
rustc --version
protoc --version
python -m pip install -r requirements.txt
python -m pip install -e . tensorboard psutil
python -m pip install 'opentelemetry-api>=1.39.0' 'opentelemetry-sdk>=1.39.0' \
    'opentelemetry-exporter-otlp-proto-http>=1.39.0'
python -m pip install --no-cache-dir --no-deps --force-reinstall "$TORCHFT_SRC"
python -m pip list --format=freeze > "$OUT/packages.txt"
```

安装时不要用训练仓的 `[torchft]` extra 覆盖这份 wheel。普通训练的旧版依赖回归另用独立环境。以下环境变量作用于本次 Bash 会话。`PYTHONPATH` 可保留本机 CANN 必需路径，先移除其他 TorchFT 检出路径。`LAB_DISK` 如需设置须在创建 `OUT` 前指向绝对路径，所在文件系统应支持符号链接并有空间保存两阶段 checkpoint。

### 2.2 提取附录并做预检

```bash
cd "$TITAN_SRC"
export PYTHONPATH="$TITAN_SRC${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-61000}"
export RUST_LOG=info PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE FIELD_ROOT
export LAB="$OUT/tools" DOC="$TORCHFT_SRC/torchft/recovery/ascend_910b_validation.md"
python - "$DOC" "$LAB" <<'PY'
import hashlib, re, sys
from pathlib import Path
doc, dest = map(Path, sys.argv[1:])
blocks = re.findall(r"^```(?:bash|python)\n(# 910b: ([\w.]+)\n.*?)^```$", doc.read_text(), re.M | re.S)
assert sorted(name for _, name in blocks) == ["d2d.py", "field.py", "report.py", "suite.sh", "times.py"]
dest.mkdir()
for body, name in blocks:
    (dest / name).write_text(body)
    print(hashlib.sha256(body.encode()).hexdigest(), name)
PY
bash -n "$LAB/suite.sh"
python -m compileall -q "$LAB"
sha256sum "$DOC" "$LAB"/*.py "$LAB"/*.sh > "$OUT/scripts.sha256"
date -Ins > "$OUT/start.txt"
hostname | tee "$OUT/host.txt"
getent hosts "$(hostname)"
df -h "$OUT" | tee "$OUT/disk.txt"
npu-smi info | tee "$OUT/npu-before.log"
python - <<'PY' | tee "$OUT/imports.log"
import os, sys
import torchtitan_npu
from torchtitan_npu.models.deepseek_v4.config_registry import deepseek_v4_flash
assert deepseek_v4_flash().model_spec is not None
assert "torchft.recovery" not in sys.modules
from torchtitan_npu.extensions.torchft import activate
activate()
import torch, torch_npu, torchft
from torchft import _torchft
from torchft.recovery import PROTOCOL_VERSION, ElasticStateAdapter
assert _torchft.RECOVERY_PROTOCOL_VERSION == PROTOCOL_VERSION == 1
assert _torchft.ELASTIC_RECOVERY_PROTOCOL_VERSION == 1
cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
assert len(cards) == len(set(cards)) == 8 and all(c.isdecimal() for c in cards)
print(torch.__version__, torch_npu.__version__, torchft.__file__, _torchft.__file__)
print("A", cards[:4], "B", cards[4:], "visible", torch_npu.npu.device_count())
assert torch_npu.npu.device_count() >= 8
PY
bash "$LAB/suite.sh" dry all
bash "$LAB/suite.sh" check main
```

**开跑条件**　对照卡的物理 ID、设备逻辑序号、序列号和拓扑，确认没有无关负载。记录驱动、固件、CANN、HCCL、算子包、编译选项、代理绕行和时钟域。每个副本用相邻的独立 16 端口块，默认从 61000、61016 开始，第三组从 61032 开始，另需本机动态端口。运行时预检会应用算子替换并数卡。`dry` 成功只说明配置可解析。若缺算子、卡数不符或协议不匹配，先修正环境，再用新目录复跑。

先量正常计算和通信的尾延迟。训练后端预热阶段默认 90 秒，第一次更新完成后，受监视的单段计算、通信、更新默认 3 秒。正常段也可能触发停卡，须先排除冷编译、磁盘与主机抢占造成的假故障。任务外层 `--timeout` 是阶段清理上限，不能用它证明恢复达标。

<a id="train"></a>
## 3. P0-05、P0-06 · DeepSeek-V4 Flash 与弹性 HCCL

### 3.1 先跑主拓扑

```bash
bash "$LAB/suite.sh" train main
RUN=$(cat "$OUT/latest-train.txt")
SYNC="$RUN/tp2_ep4-sync"
python "$LAB/times.py" "$SYNC" | tee "$SYNC/timing-review.jsonl"
for fault in pre_dirty post_dirty; do
    cat "$RUN/tp2_ep4-$fault/elastic_recovery.json"
done
```

`suite.sh` 每次创建独立父目录。`main` 串行执行同步、弹性票前、弹性票后三个用例。每个用例分别启动 `baseline/` 和 `fault/`，两轮使用各自的 Lighthouse、run ID 和 torchrun，关闭 torchrun 自动重拉。基线保存第 1 步，故障轮仅链接同次基线的第 1 步全局与分副本 DCP，从第 2 步继续。比较 PID 只在同一次 `fault/` 内进行。

| 检查位置 | 要看的内容 |
|---|---|
| 用例根目录 | `command.txt`、`run.log`、`exit` 和 `recovery_times.json` 或 `elastic_recovery.json`。退出码为 0、验证器输出对应 `PASS` 且证据完整才算该探针通过 |
| 两个阶段目录 | `launch.json` 的命令、卡号、端口和 run ID，`replica-*.log`、`logs-*/`、`replica-*-rank-*.json` |
| 状态与指标 | `checkpoint/step-*/.metadata`、`checkpoint/ft-replicat-*/step-*/.metadata`、`tb/`。保存钩子调用次数与磁盘 checkpoint 数分别统计 |
| 训练规模 | `deepseek_v4_flash_8p_torchft_l0` 实际运行 4 层 Flash、16 专家、1 层 MTP、序列长 256，固定种子 42。使用 C4 小数据和测试 tokenizer。生产全层、长序列和目标数据集另验 |

**同步**　比较相同 rank、相同 step 的基线和故障记录。先查首次差异发生在哪次尝试，再定位数值。主拓扑预期如下。

| 候选步 | 故障点 | 预期恢复版本与行为 | 下一次有效提交 |
|---|---|---|---|
| 2 | B0 计算完成、投票前抛普通异常 | 保留 S1，A 和 B 都重放相同输入 | 2 |
| 3 | B0 投票前改坏参数分片 | B 全组从对应 A rank 接收 S2，重试 | 3 |
| 4 | B 各 rank 已获授权却丢掉返回值 | 查本轮原证，`FINISH_LOCAL` 完成 S4，只更新一次 | 5 |
| 5 | B0 在优化器后、学习率更新前中断 | A 完成 S5 后供源，B 原位取 S5，不重复更新 | 6 |
| 6 | 无注入 | 继续下一步，检查终态、指标和 DCP | 本轮结束 |

- 第 2–6 步各 rank 尝试次数应为 `[2,2,1,1,1]`，每次两个累积单元。故障轮 A 的 `heals=[]`，B 的 `heals=[1,2,5]`，1 为启动同步。回滚时健康组同样重放，前滚时健康组可先完成授权步，下一步需等全体确认。
- 对比 `attempts`、`state`、`published`、`saves`。每个已提交版本只有一张一致的收据，同步确定性实验要求每步状态与基线精确一致，包括模型、优化器、调度器、RNG、游标、有效 token 分母和指标。TP/CP 共享的输入保持一致。排查差异时保留首次失配的 step、rank、字段、张量名与最大误差，禁止事后放宽门限。

**弹性**　探针在第 2 步注入一次，并将 `READY` 暂缓到健康组完成第 3 步。检查 `run.log`、各 rank 的 `attempts/commits/ready_ns/heals/steps`、HCCL 记录和 `elastic_recovery.json`。

```mermaid
sequenceDiagram
    participant A as A 故障组
    participant L as Lighthouse
    participant B as B 健康组
    A->>L: 票前污染，上报并申请离组
    L-->>B: 发布缩容成员表
    B->>B: 独立完成第 2、3 步及后续可用步
    A->>L: 本地就绪 READY
    L-->>B: 提交边界确定最新版本 S_M 和传输关系
    L-->>A: 重建通信域，接收 S_M
    B->>A: 同分片 rank 间 D2D
    A->>L: 恢复及数据追读完成
    B->>L: 供源确认
    L-->>A: 共同训练 M+1
    L-->>B: 共同训练 M+1
```

| 实验 | 必须看到 |
|---|---|
| `pre_dirty` | A0 出错，A 离组。B 从原副本 1 变为逻辑 0，重做第 2 步后独立提交。核对 HCCL 仍使用 B 的物理设备 |
| `post_dirty` | B0 部分更新，A 完成原授权步，并独立推进第 3 步。B 不补做缺席的优化器更新 |
| 两者共同要求 | 幸存组的 quorum 依次为 1、2、3，离组方在归队时进入 3。`3 ≤ M = rejoined_step < 6`。归队方只接收一次 S_M，双方从 M+1 共同训练。无共同下一步就不能证明恢复训练 |
| 数据与数值 | GBS 固定，主拓扑从每组 2 个累积单元变为幸存组 4 个。核对逻辑样本全集、有效 token 分母、计数、LR 和缺席数据追读。归队后同 rank 持久分片一致。对基线的 loss、grad_norm 使用探针的 `math.isclose(rel_tol=1e-3, abs_tol=1e-5)`，记录最大绝对误差 |
| 磁盘与可见性 | 对照 `skipped_checkpoints`。缺席期间第 2 至 M−1 步没有不完整的全员 DCP，离组方不补发旧指标或虚假提交。核对第 M 步后保存资格及末步 DCP |

Lighthouse 负责决定参与集合、版本与分片传输关系。设备重启、HCCL 重配、D2D、数据游标和状态校验仍由各训练进程完成。单靠心跳异常不能证明发生了正确的离组与归队。

### 3.2 补齐不同并行布局

```bash
bash "$LAB/suite.sh" check all
bash "$LAB/suite.sh" train all
```

`all` 会重新测主拓扑。可用 `bash "$LAB/suite.sh" train efsdp` 单独重跑一个 profile。预检共 17 个配置，训练共 25 个基线/故障配对。每个 profile 运行同步和两种弹性用例，`single` 只跑同步。训练前确认剩余磁盘容量。

| profile | 副本 × 每组卡数 | 组内并行度 | GBS | 额外检查 |
|---|---|---|---:|---|
| `tp2_ep4` | 2×4 | shard 2、TP 2、EP 4 | 8 | EP 为 FSDP 两倍，TP 输入、Q 头、本地分片 |
| `cp2_ep4` | 2×4 | shard 2、CP 2、EP 4 | 8 | CP 输入、token 与注意力通信 |
| `flash` | 2×4 | shard 4、EP 4 | 16 | 标准 8 卡对照、EP all-to-all |
| `efsdp` | 2×4 | shard 4、EP 2 | 16 | 专家分片轴 2，专家参数和优化器槽位 |
| `hsdp` | 2×4 | replicate 2、shard 2、EP 2 | 16 | 组内复制轴和跨组规约分开核验 |
| `single` | 1×8 | shard 8、EP 8 | 16 | 只注入第 2、4 步。无外部恢复源，脏状态另做退出负例 |
| `small` / `workers` | 2×2 | shard 2、EP 2 | 8 | 小模型，分别 0 / 2 个加载进程，检查预取、重放及 worker 退出 |
| `triple` | 3×2 | shard 2、EP 2 | 12 | 小模型，第三组端口、余下两组样本划分和选源 |

检查 `EP` 整除 `dp_shard × CP × TP`、实际网格、模型头数与专家数、全局批量和内存约束。弹性模式还须保证每个初始副本至少一个完整累积单元。矩阵列出可用配方，其他合法配置仍需按实际通信域补测。

<a id="pair"></a>
## 4. P0-03 · 独立验证原位写回和显存边界

`d2d.py` 只用两张卡，直接调用 [RecoveryTransport](transport.py) 和 [PGTransport](../checkpointing/pg_transport.py)。本版先将分块接收到临时设备缓冲，再在设备上 `copy_` 到原张量。原位指目标对象与显存地址不变，仍需测临时空间。生产路径的 DTensor、真实优化器分片与恢复 ACK 还要由第 3、5 节核验。

```bash
IFS=, read -ra CARDS <<< "$ASCEND_RT_VISIBLE_DEVICES"
pair910b() (
    set -euo pipefail
    export ASCEND_RT_VISIBLE_DEVICES="$1"
    export TORCHFT_RECV_CHUNK_BYTES="$2"
    local n="$3" dir
    shift 3
    dir=$(mktemp -d "$OUT/pair-XXXXXXXX")
    printf '%s %s %s %s\n' "$ASCEND_RT_VISIBLE_DEVICES" "$TORCHFT_RECV_CHUNK_BYTES" "$n" "$*" \
        | tee "$dir/case.txt"
    timeout --kill-after=30s 300s python -m torch.distributed.run --standalone \
        --nproc-per-node=2 --max-restarts=0 "$LAB/d2d.py" "$dir" --bytes "$n" "$@" \
        2>&1 | tee "$dir/run.log"
    python "$LAB/report.py" pair "$dir" | tee "$dir/stats.jsonl"
)
pair="${CARDS[0]},${CARDS[4]}"
for n in 1048575 1048576 1048577 68157477; do
    pair910b "$pair" 1048576 "$n"
done
pair910b "$pair" 1048576 2097189 --corrupt
pair910b "${CARDS[4]},${CARDS[0]}" 16777216 68157477
```

- 第 0 次预热。发送端每次更换种子，接收端逐字节初始化为按位取反的值。接收后逐字节回读，核对头尾各 512 字节哨兵、源端未改、目标对象、storage 与视图地址、偏移、重复别名、标量和 `ceil(bytes/chunk)` 个分块。回读在计时外。
- `--corrupt` 只改变合成消息的一个字节。应准确捕获 `recovery payload checksum mismatch`，并证明内存确已被覆盖。真实错误路径不得继续供源或确认。未收到数据、其他异常、挂死和静默成功均不能算拒错通过。此负例单独统计。
- `rank-0.jsonl`、`rank-1.jsonl` 须成对。`--cpu` 仅用于 Gloo 脚本自检，禁止将其数据填入 NPU 报告。若 HCCL 用实际驱动拒绝某种长度或偏移，记录首个失败字节数、对齐、卡对和错误，不能删掉该用例。
- 用 HCCL 日志或设备时间线核对载荷没有经主机中转。清单、校验摘要、测试准备和验证回读会有主机交互。计时内关注载荷分块、通信流到消费流的依赖和释放时机。结合真实训练的 `L0 sent/received` 检查同 rank 双端字节、视图数和恢复版本。

<a id="device"></a>
## 5. P0-01、P0-02 · 单卡缺席、真实卡死与通信域恢复

### 5.1 现场任务入口

附录 `field.py` 复用训练仓 `run_phase` 的 Lighthouse、卡号、端口、训练参数、超时和子进程清理，只替换本次 torchrun 的测试入口。下方 `--case`、`--at`、`--qualified-hccl`、`--uce-module` 属于本文脚本，不能直接传给 `tests.integration_tests.step_recovery`。每次使用新的任务名。若要重跑同名实验，另开 `OUT` 或修改任务名。

```bash
field910b() (
    set -euo pipefail
    local dir="$OUT/$1" rc
    shift
    mkdir "$dir" || exit 2
    printf '%q ' python "$LAB/field.py" "$dir/job" "$@" > "$dir/command.txt"
    if python -u "$LAB/field.py" "$dir/job" "$@" 2>&1 | tee "$dir/run.log"; then
        echo 0 > "$dir/exit"
    else
        rc=$?
        echo "$rc" > "$dir/exit"
        exit "$rc"
    fi
)
field910b base --case observe --digest
BASE="$OUT/base/job"
field910b dirty --case dirty --at 4 --digest --from-job "$BASE"
field910b post --case post --at 4 --digest --from-job "$BASE"
for id in dirty post; do
    python "$LAB/report.py" state "$OUT/$id/job"
done
```

默认 `tp2_ep4`、同步、10 步。`--from-job` 默认使用对照任务第 1 步 DCP，也可用 `--load-step` 选择中间版本。要求 profile、模式、总步数、存盘周期和摘要设置匹配。`dirty` 改坏末组 rank 0 的一个参数并在投票前报错，`post` 在该 rank 优化器后、调度器前报错。只有目标步首次尝试触发。`state` 比较所有 rank 的逐步持久状态、完整累积窗口的样本摘要、游标、RNG、计数、loss 与梯度范数，并检查同一轮收据。配合第 3 节探针核对各次重放、有效 token 分母和 TensorBoard 发布。

`job/case.json` 记录设置，`job/{baseline,fault}/` 中的 `launch.json` 记录实际命令。`job/events-副本-rank.jsonl` 记录 PID、单调时间、设备动作和候选步。`return.committed` 为实际返回版本，`step` 为进入时的候选步。`job/protocol-副本-rank.log` 记录协议时钟。`done` 仅代表作业正常结束，必须另外核对注入是否发生和状态是否正确。

### 5.2 先测默认关闭重启的打断

`gap` 先让各副本内部全员在 WORLD 域上做一次正确的 SUM 并记录 `control_sum`，排除首次建链等待。在末组 B 的指定候选步，脚本在本轮 `seal()` 标记排空之前插入一次额外的组内 HCCL all-reduce。B1–B3 提交异步操作并等待设备完成，B0 缺席，收齐入队标记后报告异常。A 没有这次缺席操作。B 成功恢复后再做一次全员 SUM 对照。现有后端负责拒绝新工作、发出中断和选择是否停止设备。这个实验会真的阻塞通信，**默认关闭原地重启仍可能调用停卡**。

```bash
if field910b gap-off --case gap --at 4 --digest --from-job "$BASE"; then
    echo '作业正常结束，核查是否发生停卡和恢复，以及是否真正阻塞'
else
    echo '作业已失败，保留退出码并核查是否按预期拒绝原地重启'
fi
python "$LAB/report.py" gap "$OUT/gap-off/job" | tee "$OUT/gap-off/unblock.jsonl"
```

| 检查 | 判据 |
|---|---|
| 注入是否成立 | B1–B3 都有 `collective.enter → posted`，且在 B0 的 `inject` 前已入队，退出不早于触发。用设备时间线确认 Work 在等待。`unarmed`、`unexpected_completion`、缺 rank 或仅有 sleep 算无效注入 |
| 是否及时打断 | 逐卡查 `abort_inflight`、`stop_device`、`collective.error/exit` 及 T1/T2，列出最慢 rank。脚本给出入队与触发到退出两个间隔。后端先给已退栈的操作至多 0.2 秒排空，再对仍阻塞的本代请求停卡。按 T1→T2 的 2 秒目标另判，缺 T2 不能宣称全组及时退出 |
| 是否正确拒绝 | 已停卡且无重启资格时，应终止本轮恢复，不得出现错误的 T4、继续提交或输出半写 DCP。若通信自行报错且设备未停，单列该分支。进程被外层超时杀掉不能算打断成功 |

**再测真实单卡异常。** 使用 `--case observe` 的独立作业和平台认可的测试通道，让平台侧记录具体设备、目标 rank、错误类型和实际触发时刻。分别覆盖某卡卡在 FSDP/TP/CP/EP 的组内操作、跨副本规约和等待设备同步。至少做一次无主动 Python 报错的静默阻塞，验证本地监视器与远端通知两条路径。对照 `gap` 的通知触发结果。区分底层 HCCL 自身超时、TorchFT 打断、驱动复位和外围重拉。

### 5.3 再测具备纯通信重启资格的作业

仅在当前驱动与固件组合已验证纯通信中断后 HBM 可信、无旧写残留、允许进程内停启设备时运行。`--qualified-hccl` 将 `--fault-tolerance.allow-hccl-restart` 传给底层配方。它不会把未知设备错误、OOM 或 UCE 自动判为纯通信错误。

```bash
field910b gap-on --case gap --at 4 --qualified-hccl --digest --from-job "$BASE"
python "$LAB/report.py" gap "$OUT/gap-on/job"
python "$LAB/report.py" device "$OUT/gap-on/job"
python "$LAB/report.py" state "$OUT/gap-on/job"
python "$LAB/report.py" latency "$OUT/gap-on/job"
```

1. 对照 `worker`、`inventory`、`stop_device.begin/end`、`restart_device.begin/end` 及 `ack_stop_and_wait_device_ready.end`。核实本次停卡完成后才重启，没有残余优化器写，`rebuild_all_resources=True`，纯通信路径 `disable_tensor_unsafe_check=True`。未停卡的健康 rank 不应被无故重启。检查延迟到达的旧超时没有停掉下一代。
2. 以 `inventory.axes/fsdp/registered` 和平台 HCCL 日志建立故障前域清单。对每个本地设备和域核对 `resume_hccl_comm` 调用、结果、rank 列表及首个正确操作。跨副本 PG 在新 quorum 用新 handles 重建，核对 `reconfig_transport.begin/end`、实际成员和物理 rank。Python 对象 ID 只在同一 PID 内有意义。脚本不直接拦截原生 `resume_hccl_comm`，发现 `unmapped` 要补全映射，缺底层证据须标待补。
3. 后端对去重的单轴网格、FSDP 分组及大于一员的跨副本组用整数 1 做 SUM，结果必须等于组规模。再从真实训练或设备 trace 检查下表。没有在该配方启用的域标“不适用”，实际使用却未验证的域标“未测”。
4. 比较下一步及后续多步状态、吞吐、DCP 和同 PID。仅原生 API 返回成功、通信器重建成功或只有 rank 0 出日志都不足以通过。

| 域 | 推荐 profile | 恢复后需有证据的操作 |
|---|---|---|
| 默认组、数据轴、loss / batch | `flash`、`tp2_ep4` | 同组参与范围，计数、loss 分母和有效 token 规约 |
| FSDP、专家 FSDP、HSDP | `efsdp`、`hsdp` | 参数 all-gather、梯度 reduce-scatter、复制轴 all-reduce，以及 forward 后重分片使用的域 |
| TP、CP | `tp2_ep4`、`cp2_ep4` | 头切分或上下文通信，逐分片与基线匹配 |
| EP | 所有启用 EP 的配方 | 专家分发、回收和反向 all-to-all，含空专家、偏斜路由与计数 |
| 跨组 | 双组与 `triple` | 梯度规约、同分片 P2P、缩容时不触达离线卡、归队后新成员首次共同规约 |

域记录建议按 `run / quorum / PID / 物理卡 / 域名 / 成员 / 恢复动作 / 首个操作 / 预期值 / 实测值 / 日志位置` 逐行保存。全量采集性能 trace 的批次与时延测量批次分开。

<a id="uce"></a>
## 6. P0-04 · 真实 UCE 上报、分级、修复和 unsafe 清除

先用厂商支持的事件通道在单卡确认可观测性，再做双卡通信波及测试，最后做 8 卡训练。单卡、双卡结果单列。每次只注入一个已标识的真实事件，记录事件 ID、时间、设备、PID、受影响地址区间、原始错误和 `check_uce_in_memory(device)` 的 `mem_type`。脚本不包含驱动注错命令，也不以 `raise RuntimeError("UCE")` 代替平台事件。

### 6.1 接入现场回执

训练仓 `torchtitan_npu/extensions/torchft/backend/uce.py` 定义了 `UcePolicy`。现场 Python 模块需提供 `make_policy(backend) -> UcePolicy`，脚本在每个训练进程创建 `HcclBackend` 后、首次会合前绑定一次。这个工厂名是本文脚本的入口约定。回调的实际实现取决于现场驱动和事件服务，仓库未提供通用回执模块。

| 成员 | 现场实现和取证要求 |
|---|---|
| `classify_memory(device, error, mem_type)` | 依据当前版本的真实错误和内存事件返回 `UceTier.CLEAN / REPAIR / FATAL`。原始整数与 Tier 不能直接互转 |
| `repair_confirmed(device, mem_type)` | 按设备、原事件 ID、地址和时间窗查同一次修复的成功回执。由模块关联事件上下文。这里仅查证，防止重复发起底层修复 |
| `refresh_and_verify_remaining(device)` | 盘点并重建、校验 checkpoint 之外的存活分配，包括常量、缓存、工作区和外部组件持有的分配。记录遗漏和残留 unsafe 数 |
| `max_events / window_seconds` | 实验前固定为正整数次数和正的有限秒数，另测窗口内超限、边界和窗口外复发 |

未绑定、现场策略不可信或无法关联回执时只验退出分支。两项核验回调都须有真实证据才返回 `True`。缓存分配器必须启用，环境变量 `PYTORCH_NO_NPU_MEMORY_CACHING` 即使值为 `0` 也会触发拒绝。

```bash
# 运行前准备现场模块，设 UCE_MODULE 为其可导入的 Python 模块名。
# 先在无注错作业中确认模块加载、设备号、事件关联和同版本基线。
unset PYTORCH_NO_NPU_MEMORY_CACHING
python - "${UCE_MODULE:?需要平台提供的 UCE 策略模块}" <<'PY'
import importlib, sys
from torchtitan_npu.extensions.torchft import activate
activate()
assert callable(importlib.import_module(sys.argv[1]).make_policy)
PY
field910b uce-base --case observe --uce-module "$UCE_MODULE" --steps 100 --digest
# 单独启动下行，在外部平台按目标步骤触发一次已批准的事件。前台等待作业结束。
field910b uce-one --case observe --uce-module "$UCE_MODULE" --steps 100 --digest \
    --from-job "$OUT/uce-base/job"
python "$LAB/report.py" device "$OUT/uce-one/job"
python "$LAB/report.py" state "$OUT/uce-one/job"
```

如其他卡会被纯通信中断波及，先完成第 5 节的资格验证，再给对应作业增加 `--qualified-hccl`。在另一个终端用同一个 `OUT` 查看下列文件。`candidate / before_vote / update.begin / update.end` 是关联用的时标，不能保证人手触发落在微秒窗口。按实际事件与证书的先后分类。没有观察到 UCE 时，即使状态相同也只算无故障对照。

```bash
# B0 的设备、PID、候选步和策略回执。任务启动并创建文件后执行。
tail -n 30 -F "$OUT/uce-one/job/events-1-0.jsonl" "$OUT/uce-one/job/protocol-1-0.log"
```

### 6.2 分项判定

`report.py device` 用于预期成功的单次同步停启。若配置了 UCE 策略，它还要求至少一张卡留下 Tier 1 的分级、修复确认、接收和存活对象核验记录。它会列出 `restarted`、`tier1` 的副本和 rank，并始终标注需要平台记录。Tier 0、拒绝恢复和未命中注入的任务按下表核验，不能仅凭脚本退出码给出结论。

| 场景 | 必须确认 |
|---|---|
| Tier 0，票前、无持久污染 | `CLEAN` 与设备证据匹配，重放本地输入，验证无多余权重传输。记录实际停卡情况 |
| Tier 1，票前污染 | `REPAIR`，原 PID 存活，故障组整体取回 S_K 后重放，检查下一有效提交 |
| Tier 1，票后部分写 | 核实原证和健康组已完成 S_K+1，故障组前滚，优化器、LR、专家状态和数据计数无重复 |
| Tier 2、未知错误、复发超限、同次修复缺证、旧写未排空 | `FATAL` 或拒绝恢复，故障组不供源、不给成功确认，按外围重启流程处理 |
| 残留 unsafe、只覆盖部分 storage、遗漏存活分配、通信重建失败 | 任一项失败均终止。分别制造缺回执或不完整盘点等对照，不能为得到成功样本而关闭检查 |
| Tier 3 静默错误或进程消失 | 单列可观测边界。无设备信号需独立的静默数据错误检测。进程死亡交给外部重启，不计入进程内成功 |

**Tier 1 证据链**　逐卡对齐 `classify → stop_device → restart_device → confirm_repair → 通信重建 → 接收与校验 → verify_received → 加载 → finish → T4 → T5`。`restart_device` 应为 `rebuild_all_resources=True, disable_tensor_unsafe_check=False`。确认跟踪开关始终开启，按原 storage 聚合连续区间，去重后从字节 0 到 `storage.nbytes()` 全覆盖，无空洞或部分重叠。记录 `_recovery.check_npu_storage_is_safe` 对接收目标和加载后实际 model、buffer、优化器、调度器存活对象的结果。单看标志翻转可能漏掉局部写。平台还须证明其他分配均已刷新，禁止用手工清标代替验证。

实验开始前冻结版本、目标样本数和最低成功率。Tier 1 原地成功率分母取注入前列入候选的全部事件，分子仅计原 PID 存活、同事件修复已确认、覆盖及一致性完成并达到 T5 的事件。记录误分类、无回执、超时、退出、状态不一致和未命中注入窗口，不能只统计返回成功的任务。

<a id="time"></a>
## 7. P1-01 · 分段耗时和 30 秒目标

使用同机 `monotonic_ns`。真实卡死或 UCE 用平台事件对齐后的 T0，报告对时误差。若只有检测上界，单列 `T0_est`，不能混入实测分布。不同机器的单调时间不能直接相减。

| 里程碑 | 汇总方法 | 目标与边界 |
|---|---|---|
| T0 | 故障发生或测试触发，多个注入点取最早 | 阻塞另列入队到打断、打断到退出 |
| T1 | 故障组最早检测或本代中断通知 | 检测目标 ≤ 3 秒 |
| T2 | 故障组最晚退出旧轮并汇聚 | T2−T1 目标 ≤ 2 秒 |
| T3 | 故障组最晚设备就绪。无设备动作取 T2 | 设备及重进预算 10 秒，进入会合累计上限 15 秒 |
| quorum → PG ready | 对每个 rank 分别计时后取最大值 | 重配预算 3 秒，另列服务端会合等待 |
| T4 | 全体恢复确认返回的最晚时刻 | 传输、写回、还原到确认预算 10 秒。外层还有 30 秒总截止 |
| T5 | 恢复版本之后首次有效共同提交的最晚时刻 | 目标为从 T0 起 ≤ 30 秒 + 同配置正常单步时间。末步没有下一步时单列终态 |

`times.py` 对第 3 节同步探针逐 rank 复算原始时钟并与 `recovery_times.json` 交叉核对。设备恢复时探针用重进会合近似 T3。它按同一 Lighthouse、run、incarnation、epoch、quorum、step 匹配 `server_arrival_ns`，排除引导轮，缺组、重复、时序异常均报错。`healthy_late=true` 表示 H 大于 F。候选步 4 的 T5 可能包含第 5 步故障，不能按独立事件计分。

**计分作业另跑**。每个作业只注入一个故障，除去逐步摘要。每种故障、拓扑和版本独立采样，先做一次冒烟，再按预先确定的样本量重复。真实设备试验同样保留失败尝试的 `exit` 和所有原始日志。

```bash
field910b clock-base --case observe --steps 40
for kind in dirty post; do
    field910b "clock-$kind" --case "$kind" --at 25 --steps 40 \
        --from-job "$OUT/clock-base/job"
    python "$LAB/report.py" latency "$OUT/clock-$kind/job" | tee "$OUT/clock-$kind/times.json"
    grep 'L0 rendezvous' "$OUT/clock-$kind/run.log"
done
```

对于 `observe` 外部事件，准备已对齐的 `T0_NS` 和故障副本编号后运行 `python "$LAB/report.py" latency "$OUT/uce-one/job" --failed 1 --t0-ns "$T0_NS"`。该命令只复算单个同步事件的客户端时钟。第 6 节带摘要的结果用于排查，正式采样须同样关闭摘要。若 `T4/T5` 缺失，记录最后一个已完成阶段与失败原因。

- 对每次单故障，从同次 `run.log` 的 `L0 rendezvous` 取故障组最后到达时间 F、其余健康组最后到达时间 H。服务端相对时钟只在同一实例内相减，不能减客户端 T0。无健康组时额外等待取零，有组缺记录时标证据不足。
- `wall = T4 − T0`，`resume = T5 − T0`。健康侧不比故障侧晚到，即 H ≤ F 时，要求 `wall ≤ 30 s`，另核 T5。健康侧更晚时仍报完整 wall、超标数量和原因。`net = wall − max(0,H−F)` 只用于定位。各段最慢 rank 可能不同，不可将各自最大值简单相加。
- 运行时对设备错误、通信超时保守预扣检测时间，`elapsed_ms` 与实测墙钟可能不同。探针通过、`ack_over_30s=false` 或 `net` 较小都不能单独证明达标。
- 弹性模式另列离组耗时、缺席步数、健康组独立提交数、READY 等待、传输与追读、`ready_to_ack_ms`、首次共同提交。长时间离组和 READY 到 ACK 都不能直接套用同步 30 秒口径。

<a id="perf"></a>
## 8. P1-02、P1-03、P1-04 · 开销、带宽与长期稳定性

### 8.1 无故障开销

`plain` 不装故障和计时钩子，用训练日志的稳定区间有效 token 数与墙钟时间算吞吐。`measure` 在相同训练步末尾同步设备，逐 rank 记录单步、授权调用和分配器峰值。两类分开报告。`ordinary` 使用训练仓的 `deepseek_v4_flash_8p_torchft` 普通配方，关闭其弹性开关。同步和弹性快恢均用同一模型规模的 L0 配方。核实各轮实际 world size、GBS、序列长、通信域、精度、优化器、日志、数据和 checkpoint 频率后再比。

```bash
for mode in ordinary synchronous elastic; do
    field910b "plain-$mode" --case plain --mode "$mode" --profile flash --steps 220 --timeout 7200
    field910b "measure-$mode" --case measure --mode "$mode" --profile flash --steps 220 --timeout 7200
    python "$LAB/report.py" perf "$OUT/measure-$mode/job" --warmup 20 \
        | tee "$OUT/measure-$mode/perf.json"
done
```

- 示例舍弃前 20 步、末步和周期性全局存盘步，取每步最慢 rank，再汇总均值、p50、p95、p99 和最大值。全量吞吐另报含存盘的整段结果。固定频率与环境，建议交换运行顺序后重复三轮以上。意外恢复、少卡、热降频、其他作业干扰均须标注。
- 总耗时增幅为 `100 × (候选平均步时 / 对照平均步时 − 1)%`，吞吐损耗为 `100 × (1 − 候选有效 tokens/s / 对照有效 tokens/s)%`。另比较弹性开启但成员不变时相对同步的增幅。普通配方与 L0 还有专家统计、数据和提交语义差异，只能用于端到端对照。
- `vote_ratio_pct` 是逐步最大 `should_commit` 包围时间之和占逐步最大步时之和的百分比，含等待和 Python 开销。`AuthorizeCommit` 的**配对均值增幅目标 < 1%** 需要另有仅授权机制不同的等价基线，结合 `torchft::authorize_commit` profiler 区间确认。没有可比基线时报告未测，禁止跳过真实授权再更新模型。
- `peak` 和 `reserved` 为各进程观测到的最大分配/预留字节。另用设备侧采样记录总 HBM、通信器占用、恢复瞬时峰值、恢复后驻留与增长，标明采样周期。带摘要或全量 trace 的结果不并入正常开销。

### 8.2 传输矩阵

复用第 4 节函数。先量小块，再按剩余显存和主机内存扩大载荷。示例覆盖四组对应卡对，长消息跨过默认 1000 MiB 分界。`TORCHFT_RECV_CHUNK_BYTES` 的有效范围是 1 MiB 至 16 GiB。加测相同载荷、不同分块与反向传输。

```bash
for i in 0 1 2 3; do
    pair910b "${CARDS[i]},${CARDS[i+4]}" 16777216 268435493 --repeat 10
done
for chunk in 16777216 268435456 1048576000; do
    pair910b "$pair" "$chunk" 1048576037 --repeat 5
done
```

双卡脚本按 `去重后的单向载荷字节 / 2^30 / (最晚完成 − 最早开始的秒数)` 输出 GiB/s，包含清单、设备校验、接收写回和设备同步。排除轮次 0，负例不报带宽。多卡并发用第 5 节整组恢复，核查所有卡对，按相同时间窗汇总去重载荷，每一份传输只算发送或接收一侧。分别报告链路、含校验的有效带宽和整组从导出至最终 ACK 的时间，**后者最慢 rank 目标 ≤ 10 秒**。双卡数字不能直接乘四。核对大块时峰值、临时缓冲、流间依赖和超时清理，记录链路共享与跨 NUMA 差异。

### 8.3 连续故障与收敛

以下规模用于启动长跑。根据单步耗时、数据量和磁盘容量扩展到至少一次完整评估和目标训练周期。双阶段探针加大 `--steps` 不会增加故障次数。以下 `--at` 在同一作业内按绝对步号各注入一次。

```bash
schedule=(250 500 750 999 1250 1500 1750)
for mode in synchronous elastic; do
    field910b "long-base-$mode" --mode "$mode" --case observe --steps 2000 --timeout 43200
    for kind in dirty post; do
        field910b "long-$mode-$kind" --mode "$mode" --case "$kind" \
            --at "${schedule[@]}" --steps 2000 --timeout 43200 \
            --from-job "$OUT/long-base-$mode/job"
    done
done
```

- 核对每个 `inject` 对应唯一计划、证书、恢复结果和后续提交。弹性归队可能跨过预定步，漏触发要单列并调整间隔复测。`field.py` 没有第 3 节的 READY 延迟，真实离组长度取决于实测。若末步才归队，延长任务验证下一步。
- 分开做间隔故障与同一步连续失败，覆盖保存前后、数据 epoch 切换、学习率拐点、worker 预取、慢组拖尾和末步。记录进程 RSS、HBM、文件描述符、线程、通信器、未结束 Work、DCP 队列及每轮恢复长尾。比较每次恢复后相同窗口的稳定值，排查持续增长。
- 对照无故障、同步和弹性曲线，按累计有效 token 对齐，比较 loss、梯度范数、LR、样本覆盖、专家负载、路由偏斜、非有限值及验证集指标。用重复无故障实验事先确定自然波动区间和业务门限。C4 小数据重复长跑只验证稳定性。正式收敛实验需目标模型、真实数据和训练周期，附配方差异与多种子结果。
- 单机 8 卡完成后，对实际部署的跨机、两组各 8 卡和目标网格复测。本文的单机启动器不负责跨机编排。跨机先校准时钟，另测链路拥塞、网络分区和慢节点，不能外推单机时延。

<a id="negative"></a>
## 9. P0-07、P0-08 · 失败边界、磁盘续训及导入隔离

### 9.1 可执行的退出和重启对照

```bash
# 一组八卡没有独立干净供源。先完成第 3 节 single 正常用例。
if field910b no-source --profile single --case dirty --at 4; then
    echo '异常，脏状态在无外部源时继续运行' >&2
    exit 1
fi
grep -hF 'no published clean recovery source' "$OUT/no-source/job/baseline"/replica-*.log
```

确认该作业确已进入第 4 步、执行了污染注入且没有成功恢复或提交第 4 步。若只看到启动失败、OOM 或外层超时，应判为没有覆盖指定负例。先检查卡和残留进程再跑下一组。

```bash
# 第 4 步恢复，第 6 步存盘，保持总步数和调度器配方不变。
field910b disk-base --case observe --interval 6 --digest
field910b disk-fault --case dirty --interval 6 --at 4 --digest --from-job "$OUT/disk-base/job"
python "$LAB/report.py" state "$OUT/disk-fault/job"
field910b disk-load --case observe --interval 6 --load-step 6 --digest --from-job "$OUT/disk-fault/job"
python "$LAB/report.py" state "$OUT/disk-load/job"
```

新作业仅链接所选版本的全局与分组 DCP，重新创建 Lighthouse 和训练进程。检查 `launch.json` 确实加载 6，第一条有效提交为 7，逐 rank 对比 7–10 步。另用隔离副本混入更新的本地游标、缺失的 `.metadata`、坏分片和不匹配的弹性数据布局，核查显式加载 K 时只使用 K 对应的进度，证据缺失时应拒绝恢复。保留原始 checkpoint，不对唯一基线做破坏性实验。

### 9.2 需要平台或专用测试夹具的补项

| 编号 | 操作 | 通过条件 |
|---|---|---|
| P0-07a | 让授权回复延迟到下一代、重复投票、原证不可查询，另测 Lighthouse 丢失 | 沿原 run、incarnation、epoch 和 commit 查证。旧回复不改变新尝试，未知授权不猜测，控制面丢失由外部重启 |
| P0-07b | 分别阻断传输清单、中间块、最后一块和 ACK，测试布局、dtype、分片坐标和版本错误 | 不给出假成功，不复用半写状态，已投递 Work 在剩余预算内排空或随作业退出，无旧流继续覆盖新权重 |
| P0-07c | 同一步连续失败至超过配置上限、恢复中再失败、迟到看门狗回调 | 默认连续恢复上限为 3，检查第 4 次连续失败退出。成功提交会重置计数。旧代超时不得影响新代 |
| P0-07d | 弹性下限等于初始副本数、多组同时出错、健康组最后一个可用源消失、READY 迟到 | 不越过下限，不向污染或已离组进程取数。无合法方案则退出，末步不写缺组 DCP |
| P0-08a | 新解释器分别测试未安装 TorchFT、旧版 0.2.0、当前 wheel，运行对应普通配方、旧 TorchFT、显式 L0 | 普通导入不触发恢复插件。缺协议时显式入口给出诊断。默认同步路径无弹性离组。保留各环境 wheel 路径及正常训练日志 |
| P0-08b | 在梯度累积、EP 交换、FSDP 前反向、裁剪和优化器不同边界打断 | 检查未完成梯度、缓存、异步写、FSDP 重分片状态、专家计数和 RNG。无法确认旧操作已结束时退出 |
| P1-04a | 同步/弹性下分别延迟健康组计算、写盘、日志、READY 和数据追读 | 分清健康拖尾、故障恢复和归队追读。记录真实等待，核对超时及重复会合是否符合预期 |

<a id="result"></a>
## 10. 回传证据与结论

一行只填写一次事件，分开记录**通过、失败、证据不足、未测、不适用**。负例通过需要观察到预期拒绝原因。不能把所有非零退出都归为通过。每次失败保留注入前最后一次正确提交、首错、最后一个完成的里程碑、所有 rank 日志和退出方式，再单开目录复测。

| 实验 ID / 模式 / profile | run / epoch / quorum / 卡与 PID | 注入证据与版本 | 健康侧行为 / 实际参与集合 | 恢复版本 / 首次共同步 | T4、T5 相对 T0 / H−F | 数值、显存与设备证据 | 结论 / 路径 |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

汇总时给出总尝试、实际命中、通过、超时、外层退出、错误恢复、未测数量及每种故障的时延分布。未经平台验证的 UCE、实际设备停启、生产数值或 SLA 不给出“已通过”结论。

```bash
date -Ins > "$OUT/end.txt"
npu-smi info | tee "$OUT/npu-after.log"
find "$OUT" -type f \( -name case.json -o -name launch.json -o -name exit -o -name done \
    -o -name recovery_times.json -o -name elastic_recovery.json \) | sort > "$OUT/index.txt"
du -sh "$OUT"
```

保留整棵目录、原始版本、命令、脚本校验值、DCP、TensorBoard、原生驱动与 HCCL 日志、平台事件回执以及逐域和逐卡统计。`--from-job` 生成的链接可能是绝对路径，跨机归档时同时保存其源目录并验证解包后的链接可解析。归档前确认训练进程都已退出。

**实现核对入口**　TorchFT 的 [ManagerEx](manager_ex.py)、[时限](budget.py)、[恢复传输](transport.py)、[同步控制面](../../src/recovery.rs) 和 [弹性控制面](../../src/recovery/elastic.rs)。训练仓 `3de43c9` 的 `tests/integration_tests/step_recovery.py`、`step_recovery_probe.py`、`step_recovery_elastic.py`、`torchtitan_npu/extensions/torchft/backend/`、`adapter/state.py`、`trainer/checkpoint.py` 和 `torchtitan_npu/models/deepseek_v4/config_registry.py`。相关资料见[协议说明](README.md)及[8 卡清单](ascend_910b_8p_checklist.md)。

## 附录 · 可提取的实验参考脚本

按[第 2 节](#setup)一次性提取以下五个文件，放在本轮证据目录。Python 保持断言开启。各脚本依赖本文锁定的两仓版本，其中带下划线的接口只用于这些实验。

<details>
<summary>A. suite.sh · 双阶段训练矩阵</summary>

```bash
# 910b: suite.sh
set -euo pipefail
cd "$TITAN_SRC"
stage=${1:-dry}
scope=${2:-main}
case "$stage" in
  dry) extra=(--dry-run) ;;
  check) extra=(--check-runtime) ;;
  train) extra=() ;;
  *) echo "用法 bash suite.sh dry|check|train main|all|profile" >&2; exit 2 ;;
esac
case "$scope" in
  main) profiles=(tp2_ep4) ;;
  all) profiles=(tp2_ep4 flash cp2_ep4 efsdp hsdp single small workers triple) ;;
  *) profiles=("$scope") ;;
esac
parent=$(mktemp -d "$OUT/$stage-XXXXXXXX")
printf '本轮目录 %s\n' "$parent"
printf '%s\n' "$parent" > "$OUT/latest-$stage.txt"
for profile in "${profiles[@]}"; do
  for fault in sync pre_dirty post_dirty; do
    args=()
    if [[ $fault != sync ]]; then
      if [[ $profile == single ]]; then continue; fi
      if [[ $stage != train && $fault == post_dirty ]]; then continue; fi
      args=(--recovery-mode elastic --elastic-fault "$fault")
    fi
    dir="$parent/$profile-$fault"
    mkdir "$dir"
    cmd=(python -u -m tests.integration_tests.step_recovery --dump_folder "$dir"
         --profile "$profile" --steps 6 --timeout 1700 "${args[@]}" "${extra[@]}")
    printf '%q ' "${cmd[@]}" > "$dir/command.txt"
    printf '\n' >> "$dir/command.txt"
    if "${cmd[@]}" 2>&1 | tee "$dir/run.log"; then
      echo 0 > "$dir/exit"
    else
      rc=$?
      echo "$rc" > "$dir/exit"
      exit "$rc"
    fi
    if [[ $stage == train ]]; then
      if [[ $fault == sync ]]; then
        test -s "$dir/recovery_times.json"
        grep -Fq "L0 PASS $profile," "$dir/run.log"
      else
        test -s "$dir/elastic_recovery.json"
        grep -Fq "L0 elastic PASS $profile $fault," "$dir/run.log"
      fi
    fi
  done
done
```

</details>

<details>
<summary>B. d2d.py · 双卡分块写回与坏载荷</summary>

```python
# 910b: d2d.py
import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from torchft.process_group import ProcessGroupWrapper
from torchft.recovery import DataPosition, RecoveryState
from torchft.recovery.budget import RecoveryBudget
from torchft.recovery.protocols import SnapshotMetadata
from torchft.recovery.transport import RecoveryTransport, _shards

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("--bytes", type=int, default=65 * 2**20 + 37)
p.add_argument("--repeat", type=int, default=5)
p.add_argument("--cpu", action="store_true", help="仅用于本地自检")
p.add_argument("--corrupt", action="store_true", help="只在测试消息中改一字节")
a = p.parse_args()
rank = int(os.environ["RANK"])
if int(os.environ["WORLD_SIZE"]) != 2 or a.bytes < 1 or a.repeat < 1:
    p.error("需要两个进程，正数 bytes 和 repeat")
if a.cpu:
    dev = torch.device("cpu")
else:
    import torch_npu
    dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(dev)

def sync():
    if not a.cpu:
        torch_npu.npu.synchronize()

dist.init_process_group("gloo" if a.cpu else "hccl", timeout=timedelta(seconds=60))
pg = ProcessGroupWrapper(pg=dist.group.WORLD)
channel = RecoveryTransport(pg, dev)
out = a.out / f"rank-{rank}.jsonl"
# 头尾各保留 512 字节。重复别名只允许发送一次。
base = torch.full((a.bytes + 1024,), 90, dtype=torch.uint8, device=dev)
x = base[512:-512]
ptr = (base.data_ptr(), x.data_ptr(), x.storage_offset())
send = pg.send
flips = []

def flip(tensors, dst_rank, tag):
    # 协议 v1 的首个张量在清单摘要之后发出。让发送缓冲活到本次传输完成。
    if tag == 3 and not flips:
        t = tensors[0].clone()
        t[0] = 255 - int(t[0].item())
        flips.append(t)
        tensors = [t]
    return send(tensors, dst_rank, tag)

if a.corrupt and rank == 0:
    pg.send = flip
with out.open("x") as f:
    for i in range(a.repeat + 1):
        flips.clear()
        gen = torch.Generator().manual_seed(42 + i)
        expected = torch.randint(256, (a.bytes,), generator=gen, dtype=torch.uint8)
        x.copy_(expected if rank == 0 else expected.bitwise_not())
        state = RecoveryState(1, i, {"committed_step": i}, {"step": i, "batches_committed": i},
                              {"w": x, "tie": x}, {}, {"lr": 0.25 if rank == 0 else -1.0},
                              DataPosition(0, i, 0, "cross_replica_logical"), {})
        meta = SnapshotMetadata("pair", 0, i, f"s{i}", None, "A", 0, 1, i, i)
        views = _shards(state, dev)[2]
        chunk = channel._recv_chunk_bytes()
        assert len(views) == (a.bytes + chunk - 1) // chunk
        assert sum(v.nbytes for v in views) == a.bytes
        dist.barrier()
        sync()
        mem = {}
        if not a.cpu:
            npu = torch_npu.npu
            npu.reset_peak_memory_stats()
            mem = dict(alloc0=npu.memory_allocated(), reserved0=npu.memory_reserved())
        t0 = time.monotonic_ns()
        budget = RecoveryBudget()
        budget.start("d2d", 10)
        if rank == 0:
            channel.send_state([1], meta, state, budget)
            assert len(flips) == int(a.corrupt)
        else:
            try:
                state = channel.receive_state(0, meta, state, budget)
            except ValueError as exc:
                if not a.corrupt or str(exc) != "recovery payload checksum mismatch":
                    raise
            else:
                assert not a.corrupt, "破坏载荷后仍然成功"
                assert state.scheduler["lr"] == 0.25
        sync()
        t1 = time.monotonic_ns()
        budget.remaining()
        if not a.cpu:
            mem.update(peak=npu.max_memory_allocated(), reserved_peak=npu.max_memory_reserved())
        assert state.model["w"] is x and state.model["tie"] is x
        assert ptr == (base.data_ptr(), x.data_ptr(), x.storage_offset())
        assert (base[:512].cpu() == 90).all() and (base[-512:].cpu() == 90).all()
        if rank == 1 and a.corrupt:
            expected[0] = 255 - int(expected[0])
        assert torch.equal(x.cpu(), expected), "有效区间内容不符"
        row = dict(rank=rank, device=str(dev), iteration=i, repeat=a.repeat, start_ns=t0, end_ns=t1,
                   nbytes=a.bytes, chunk=chunk, views=len(views), negative=a.corrupt, **mem)
        print(json.dumps(row), file=f, flush=True)
dist.barrier()
dist.destroy_process_group()
```

</details>

<details>
<summary>C. field.py · 单次作业、设备事件与连续故障</summary>

```python
# 910b: field.py
import argparse
import importlib
import json
import logging
import os
import time
from pathlib import Path
from unittest.mock import patch

def launch():
    from tests.integration_tests import step_recovery as st

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--profile", choices=st.PROFILES, default="tp2_ep4")
    p.add_argument("--case", choices=["plain", "measure", "observe", "gap", "dirty", "post"], required=True)
    p.add_argument("--mode", choices=["synchronous", "elastic", "ordinary"], default="synchronous")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--timeout", type=int, default=1700)
    p.add_argument("--at", type=int, nargs="+", default=[])
    p.add_argument("--from-job", type=Path)
    p.add_argument("--load-step", type=int, default=1)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--digest", action="store_true")
    p.add_argument("--qualified-hccl", action="store_true")
    p.add_argument("--uce-module")
    a = p.parse_args()
    spec = st.PROFILES[a.profile]
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[:spec.width * spec.replicas]
    if len(cards) != spec.width * spec.replicas or len(set(cards)) != len(cards):
        p.error("卡数或映射错误")
    if a.mode == "ordinary" and (a.profile != "flash" or a.case not in ("plain", "measure") or a.from_job):
        p.error("普通 TorchFT 对照仅运行 flash 的 plain 或 measure，各自从头开始")
    if a.timeout <= 0 or a.steps < 3 or (a.mode == "elastic" and spec.replicas < 2):
        p.error("检查超时、步数和初始副本数")
    if bool(a.at) != (a.case in ("gap", "dirty", "post")) or sorted(set(a.at)) != a.at:
        p.error("仅 gap/dirty/post 需要 --at，按步骤递增且不可重复")
    if a.interval < 1 or not 1 <= a.load_step < a.steps or (a.load_step != 1 and not a.from_job):
        p.error("检查保存周期、来源和加载步")
    if any(s < max(3, a.load_step + 2) or s >= a.steps for s in a.at):
        p.error("至少预留两个启动步和一个恢复后的共同步")
    if a.case in ("plain", "measure") and (a.digest or a.uce_module or a.qualified_hccl):
        p.error("性能对照不带注入、摘要或设备修复选项")
    if a.uce_module and "PYTORCH_NO_NPU_MEMORY_CACHING" in os.environ:
        p.error("UCE 作业须启用缓存分配器")
    if a.uce_module and a.case != "observe":
        p.error("真实 UCE 使用独立 observe 作业")
    root = a.root.resolve()
    root.mkdir()
    phase = "baseline"
    if a.from_job:
        src = a.from_job.resolve()
        old = json.loads((src / "case.json").read_text())
        assert (src / "done").exists()
        assert all(old[k] == vars(a)[k] for k in ("mode", "profile", "steps", "digest", "interval"))
        saved = src / ("fault" if old["from_job"] else "baseline")
        (root / "baseline").symlink_to(saved, target_is_directory=True)
        phase = "fault"
    args = dict(vars(a), from_job=str(src) if a.from_job else None)
    (root / "case.json").write_text(json.dumps(args, default=str, indent=2))
    start = st.start_child

    def link(root, replicas):
        sub = [Path("checkpoint"), *(Path("checkpoint") / f"ft-replicat-{i}" for i in range(replicas))]
        for d in sub:
            source = root / "baseline" / d / f"step-{a.load_step}"
            assert (source / ".metadata").is_file() and any(source.glob("*.distcp")), source
            dest = root / "fault" / d
            dest.mkdir(parents=True, exist_ok=True)
            (dest / source.name).symlink_to(source.resolve(), target_is_directory=True)

    def child(cmd, **kw):
        j = cmd.index("--module")
        assert cmd[j + 1] == "tests.integration_tests.step_recovery_probe"
        cmd[j:j + 2] = [str(Path(__file__).resolve())]
        cmd[cmd.index(f"--checkpoint.interval={st.CHECKPOINT_INTERVAL}")] = f"--checkpoint.interval={a.interval}"
        if a.from_job:
            cmd[cmd.index("--checkpoint.load-step=1")] = f"--checkpoint.load-step={a.load_step}"
        if a.mode == "ordinary":
            cmd[:] = [x.replace("deepseek_v4_flash_8p_torchft_l0", "deepseek_v4_flash_8p_torchft")
                      for x in cmd if not x.startswith("--fault-tolerance.run-id=")]
            cmd.append("--fault-tolerance.no-enable-elastic")
        if a.qualified_hccl:
            cmd.append("--fault-tolerance.allow-hccl-restart")
        kw["env"]["FIELD_ROOT"] = str(root)
        return start(cmd, **kw)

    with patch.object(st, "start_child", child), patch.object(st, "link_start", link):
        st.run_phase(root, a.profile, a.steps, phase, cards, a.timeout, a.mode)
    if a.at:
        file = root / f"events-{spec.replicas - 1}-0.jsonl"
        assert [e["step"] for e in map(json.loads, file.read_text().splitlines()) if e["event"] == "inject"] == a.at
    (root / "done").touch()

def worker(root):
    import torch
    import torch.distributed as dist
    cfg = json.loads((root / "case.json").read_text())
    ordinary = cfg["mode"] == "ordinary"
    if ordinary:
        from torchtitan_npu.extensions.torchtitan.experiments.torchft.trainer import FaultTolerantTrainerEx as Trainer
    else:
        from torchtitan_npu.extensions.torchft import activate
        activate()
        from torchtitan_npu.extensions.torchft.backend.hccl import HcclBackend
        from torchtitan_npu.extensions.torchft.backend.uce import UceRecovery
        from torchtitan_npu.extensions.torchft.trainer.step import TrainingStep
        from torchtitan_npu.extensions.torchft.trainer.trainer import StepRecoveryTrainer as Trainer
        from torchft.recovery import DirtyStateError, ManagerEx
    from torchtitan.train import main
    import torch_npu
    kind = cfg["case"]
    if kind == "plain":
        return main()
    r, k = int(os.environ["L0_TEST_REPLICA"]), int(os.environ["RANK"])
    log = root / f"events-{r}-{k}.jsonl"
    log.touch(exist_ok=False)
    clock = time.monotonic_ns
    seen = set()
    vote_ns = step = 0
    target = False

    def record(event, **data):
        row = dict(ns=clock(), pid=os.getpid(), replica=r, rank=k, step=step, event=event, **data)
        with log.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    record("worker", cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    train = Trainer.train_step
    if not ordinary:
        vote = ManagerEx.should_commit
    npu = torch_npu.npu

    def timed_vote(m, *args, **kw):
        nonlocal vote_ns
        begin = clock()
        try:
            return vote(m, *args, **kw)
        finally:
            vote_ns += clock() - begin

    windows, metrics = [], []
    verify_sync = cfg["digest"] and cfg["mode"] == "synchronous"
    if verify_sync:
        from tests.integration_tests.last_words_train_probe import digest
        load_batches, publish = TrainingStep._load_batches, TrainingStep.publish
        def loaded(c):
            batches = load_batches(c)
            windows.append(digest(batches))
            return batches
        def published(c, s):
            publish(c, s)
            avg, maximum, norm, extra = c.metrics
            metrics.append([avg, maximum, norm, extra["lr"], extra["n_tokens_seen"]])
        TrainingStep._load_batches, TrainingStep.publish = loaded, published

    def timed_step(trainer, it):
        nonlocal step, target, vote_ns
        step = trainer.step
        windows.clear()
        metrics.clear()
        target = r == trainer.ft_manager.group_size - 1 and step in cfg["at"]
        vote_ns = 0
        if kind != "measure":
            record("candidate")
        begin = clock()
        train(trainer, it)
        if kind == "measure":
            npu.synchronize()
        end = clock()
        if ordinary:
            record("return", committed=trainer.step, start=begin, end=end, vote_ns=None,
                   peak=npu.max_memory_allocated(), reserved=npu.max_memory_reserved())
            return
        m = trainer.ft_manager.manager
        assert m.published_step == trainer.step
        data = {}
        if cfg["digest"]:
            from torchtitan.components.optimizer import OptimizersContainer
            from tests.integration_tests.last_words_train_probe import digest
            d = trainer.dataloader
            data = dict(model=digest(trainer.model_parts),
                        optimizer=digest(OptimizersContainer.state_dict(trainer.optimizers)),
                        lr=digest(trainer.lr_schedulers), rng=digest(trainer.adapter.bundle.committed_rng_state),
                        cursor=digest(d.state_dict() if d.num_workers else d.dataset.state_dict()),
                        ntokens=trainer.ntokens_seen, batches=m.batches_committed())
            if verify_sync:
                assert len(set(windows)) == 1 and len(metrics) == 1, (r, k, step, "replay or metrics")
                data.update(samples=windows[-1], metrics=metrics[0])
        record("return", committed=trainer.step, receipt=m.committed_id, start=begin, end=end,
               vote_ns=vote_ns, size=m.num_participants(), q=m._quorum_id, state=data,
               peak=npu.max_memory_allocated(), reserved=npu.max_memory_reserved())

    Trainer.train_step = timed_step
    if not ordinary:
        ManagerEx.should_commit = timed_vote
    if kind == "measure":
        return main()

    protocol = logging.getLogger("torchft.recovery")
    protocol.setLevel(logging.INFO)
    protocol.addHandler(logging.FileHandler(root / f"protocol-{r}-{k}.log", mode="x"))
    # 只在本次 torchrun 子进程内观测。保留返回值和异常，所有设备动作仍由原后端决定。
    def describe(g):
        try:
            return dict(pg=id(g), name=g.group_name, ranks=dist.get_process_group_ranks(g))
        except (KeyError, RuntimeError) as exc:
            return dict(pg=id(g), unmapped=repr(exc))

    bind_meshes = HcclBackend.bind_meshes
    def inventory(b, dims, fsdp_groups=()):
        from torch.distributed.distributed_c10d import _pg_map
        groups = tuple(fsdp_groups)
        bind_meshes(b, dims, groups)
        meshes = dims.get_all_one_dimensional_meshes()
        record("inventory", axes={n: id(m.get_group()) for n, m in meshes.items()},
               fsdp=list(dict.fromkeys(map(id, groups))),
               registered=[describe(g) for g in tuple(_pg_map) if torch.device("npu") in g._device_types])
    HcclBackend.bind_meshes = inventory

    def trace(obj, name):
        call = getattr(obj, name)
        def traced(*args, **kw):
            info = {}
            if obj is npu:
                info = {"device": args[0], "options": kw}
            if name == "reconfig_transport":
                b, q = args[:2]
                info = dict(quorum=q.quorum_id, members=list(q.replica_ids),
                            local=[describe(g) for g in b._local_groups])
            record(name + ".begin", **info)
            try:
                result = call(*args, **kw)
            except BaseException as exc:
                record(name + ".error", error=repr(exc))
                raise
            record(name + ".end", result=str(result))
            return result
        setattr(obj, name, traced)

    for name in ("stop_device", "restart_device"):
        trace(npu, name)
    for name in ("abort_inflight", "ack_stop_and_wait_device_ready", "reconfig_transport"):
        trace(HcclBackend, name)
    if cfg["uce_module"]:
        module = importlib.import_module(cfg["uce_module"])
        original_init = HcclBackend.__init__
        def bind(b, *args, **kw):
            original_init(b, *args, **kw)
            b.bind_qualified_uce(module.make_policy(b))
            record("policy", module=module.__name__, device=b.device.index)
        HcclBackend.__init__ = bind
        for name in ("classify", "confirm_repair", "verify_received", "finish"):
            trace(UceRecovery, name)

    seal = HcclBackend.seal
    need_control = True
    def with_gap(b):
        nonlocal need_control
        # 先让全组连通同一通信器，防止把首次建链等待误记为已入队阻塞。
        if need_control:
            control = torch.ones(1, device=b.device, dtype=torch.int32)
            dist.all_reduce(control)
            total = int(control.item())
            assert total == dist.get_world_size(), ("WORLD 规约错误", total)
            record("control_sum", total=total)
            need_control = False
        if not target or step in seen:
            return seal(b)
        seen.add(step)
        need_control = True
        npu.synchronize()
        if k == 0:
            limit = time.monotonic() + 1.5
            while not all((root / f"posted-{step}-{i}").exists() for i in range(1, dist.get_world_size())):
                if time.monotonic() >= limit:
                    record("unarmed")
                    raise RuntimeError("未集齐同组入队证据")
                time.sleep(0.005)
            record("inject", point="gap")
            raise RuntimeError("lab participant omitted")
        probe = torch.ones(1, device=b.device, dtype=torch.int32)
        record("collective.enter")
        try:
            work = dist.all_reduce(probe, async_op=True)
            record("posted")
            (root / f"posted-{step}-{k}").touch()
            if work.wait() is False:
                raise RuntimeError("collective wait returned False")
            npu.synchronize()
            record("unexpected_completion")
        except BaseException as exc:
            record("collective.error", error=repr(exc))
            raise
        finally:
            record("collective.exit")
        raise RuntimeError("缺席 collective 异常完成")

    compute, update = TrainingStep.compute, TrainingStep.update
    def dirty(c):
        compute(c)
        if target and k == 0 and step not in seen:
            seen.add(step)
            w = next(c.trainer.model_parts[0].parameters()).detach()
            local = w.to_local() if hasattr(w, "to_local") else w
            local[(0,) * local.ndim].add_(42)
            npu.synchronize()
            record("inject", point="dirty")
            raise DirtyStateError("lab dirty pre-vote")

    def post(c):
        if not target or k or step in seen:
            return update(c)
        def interrupt():
            seen.add(step)
            record("inject", point="post")
            raise RuntimeError("lab interrupted before scheduler")
        with patch.object(c.trainer.lr_schedulers, "step", side_effect=interrupt):
            return update(c)

    if kind == "observe":
        def observed_compute(c):
            compute(c)
            record("before_vote")
        def observed_update(c):
            record("update.begin")
            update(c)
            record("update.end")
        TrainingStep.compute = observed_compute
        TrainingStep.update = observed_update
    elif kind == "gap":
        HcclBackend.seal = with_gap
    elif kind == "dirty":
        TrainingStep.compute = dirty
    elif kind == "post":
        TrainingStep.update = post
    main()

if __name__ == "__main__":
    if "FIELD_ROOT" in os.environ:
        worker(Path(os.environ["FIELD_ROOT"]))
    else:
        launch()
```

</details>

<details>
<summary>D. times.py · 双阶段探针和 Lighthouse 计时校验</summary>

```python
# 910b: times.py
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
def load(file):
    return json.loads((root / file).read_text())

def longest(events, end, start):
    return max(v[end] - v[start] for v in events.values()) / 1e6

assert (root / "exit").read_text().strip() == "0"
cmds = load("fault/launch.json")
ids = []
traces = {}
for r, item in enumerate(cmds):
    [run] = [x.split("=", 1)[1] for x in item["command"] if x.startswith("--fault-tolerance.run-id=")]
    ids.append(run)
    assert item["devices"]
    for k in range(len(item["devices"])):
        traces[r, k] = load(f"fault/replica-{r}-rank-{k}.json")
assert len(set(ids)) == 1
n = len(ids)
report = load("recovery_times.json")
targets = [(2, 1), (3, 2), (4, 4), (5, 5)] if n > 1 else [(2, 1), (4, 4)]
assert [(x["injected_step"], x["restored_step"]) for x in report] == targets
assert all(len(t["recoveries"]) == len(report) for t in traces.values())
recv = defaultdict(dict)
pattern = (r"L0 rendezvous run=(\S+) incarnation=(\d+) epoch=(\d+) quorum=(\d+) "
           r"step=(\d+) group=step_(\d+):\S+ server_arrival_ns=(\d+)")
for run, inc, epoch, q, step, g, ns in re.findall(pattern, (root / "run.log").read_text()):
    if run == ids[0] and q != "1":
        bucket = recv[int(inc), int(epoch), int(q), int(step)]
        assert int(g) not in bucket, (q, step, g, "重复到达记录")
        bucket[int(g)] = int(ns)
assert len(recv) == len(report), "Lighthouse 会合记录缺失或不唯一"
for i, row in enumerate(report):
    s = row["restored_step"]
    q = i + 2
    assert (q, s + 1) == (row["quorum"], row["next_commit"])
    [(key, arrivals)] = [(k, v) for k, v in recv.items() if k[2:] == (q, s)]
    assert set(arrivals) == set(range(n)), (q, set(range(n))-set(arrivals), "缺少服务端时间")
    failed = arrivals[n - 1]
    healthy = max((arrivals[j] for j in range(n - 1)), default=failed)
    tail = max(0, healthy - failed) / 1e6
    t0 = min(t["injections"][str(row["injected_step"])]["t0_ns"] for t in traces.values()
             if str(row["injected_step"]) in t["injections"])
    events = {k: v["recoveries"][i] for k, v in traces.items()}
    bad = [v for (r, _), v in events.items() if r == n - 1]
    t1 = min(v["t1_ns"] for v in bad)
    t2 = max(v["t2_ns"] for v in bad)
    t3 = max(v["t3_ns"] for v in bad)
    t4 = max(v["ack_ns"] for v in events.values())
    t5 = max(t["steps"][str(s + 1)]["committed_ns"] for t in traces.values())
    for k, v in events.items():
        assert (v["quorum"], v["step"]) == (q, s)
        assert v["enter_ns"] <= v["pg_start_ns"] <= v["pg_ready_ns"] <= v["ack_ns"]
        assert v["ack_ns"] <= traces[k]["steps"][str(s + 1)]["committed_ns"]
    assert all(t0 <= v["t1_ns"] <= v["t2_ns"] <= v["t3_ns"] <= v["enter_ns"] for v in bad)
    assert t0 <= t1 <= t2 <= t3 <= t4 <= t5
    for field, delta in zip(("detect_ms", "abort_ms", "device_ms", "wall_ms", "resume_ms"),
                            (t1-t0, t2-t1, t3-t2, t4-t0, t5-t0), strict=True):
        assert math.isclose(row[field], delta / 1e6, abs_tol=1e-6), field
    print(json.dumps(dict(**row, run=ids[0], incarnation=key[0], epoch=key[1],
                          server_tail_ms=tail, healthy_late=healthy>failed, net_ms=row["wall_ms"]-tail,
                          max_pg_ms=longest(events, "pg_ready_ns", "pg_start_ns"),
                          max_after_pg_ms=longest(events, "ack_ns", "pg_ready_ns"),
                          ack_over_30s=row["wall_ms"] > 30000,
                          overlapping_fault=(n > 1 and row["injected_step"] == 4))))
```

</details>

<details>
<summary>E. report.py · 实测记录汇总与状态对比</summary>

```python
# 910b: report.py
import argparse
import json
import math
import re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("what", choices=["pair", "gap", "device", "state", "latency", "perf"])
p.add_argument("root", type=Path)
p.add_argument("--warmup", type=int, default=20)
p.add_argument("--t0-ns", type=int)
p.add_argument("--failed", type=int)
a = p.parse_args()
root = a.root
def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines()]

def emit(**kw):
    print(json.dumps(kw, ensure_ascii=False, allow_nan=False))

def summary(seq):
    v = sorted(seq)
    assert v and all(x > 0 for x in v)
    def pct(q):
        return v[math.ceil(q * len(v)) - 1]
    return dict(count=len(v), p50=pct(.50), p95=pct(.95), p99=pct(.99), worst=max(v))

if a.what == "pair":
    samples = []
    tx, rx = rows(root / "rank-0.jsonl"), rows(root / "rank-1.jsonl")
    assert len(tx) == len(rx) and len(tx) >= 2, ("收发轮数", len(tx), len(rx))
    assert len(tx) == tx[0]["repeat"] + 1, "传输未完成所有轮次"
    for i, (x, y) in enumerate(zip(tx, rx, strict=True)):
        assert (x["rank"], y["rank"], x["iteration"], y["iteration"]) == (0, 1, i, i)
        assert all(x[k] == y[k] == tx[0][k] for k in ("nbytes", "chunk", "views", "negative", "repeat")), ("分块", i)
        assert x["device"].split(":")[0] == y["device"].split(":")[0]
        elapsed = max(x["end_ns"], y["end_ns"]) - min(x["start_ns"], y["start_ns"])
        if i:
            samples.append(elapsed / 1e6)
            emit(iteration=i, device=y["device"], chunk=x["chunk"], negative=x["negative"],
                 GiB_s=None if x["negative"] else x["nbytes"] / 2**30 * 1e9 / elapsed,
                 recv_peak_delta=y["peak"]-y["alloc0"] if "peak" in y else None)
    emit(ms=summary(samples))
    raise SystemExit

def profile(name):
    from tests.integration_tests.step_recovery import PROFILES
    return PROFILES[name]

cfg = json.loads((root / "case.json").read_text())
spec = profile(cfg["profile"])
last = spec.replicas - 1
events = {(r, k): rows(root / f"events-{r}-{k}.jsonl")
          for r in range(spec.replicas) for k in range(spec.width)}
for key, stream in events.items():
    assert stream and stream[0]["event"] == "worker", (key, "缺少启动记录")
    assert len({e["pid"] for e in stream}) == 1, (key, "PID 改变")
    assert all((e["replica"], e["rank"]) == key for e in stream), (key, "身份不符")
    assert not any(e["event"] in ("unarmed", "unexpected_completion") for e in stream), (key, "无效阻塞")

def stamp(r, k, s, event):
    matches = [e["ns"] for e in events[r, k] if e["event"] == event and e["step"] == s]
    assert len(matches) == 1, (r, k, s, event, "记录数", len(matches))
    return matches[0]

if a.what == "gap":
    assert cfg["case"] == "gap"
    for s in cfg["at"]:
        t0 = stamp(last, 0, s, "inject")
        for k in range(spec.width):
            controls = [e["ns"] for e in events[last, k]
                        if e["event"] == "control_sum" and e["total"] == spec.width]
            assert controls and min(controls) < t0, (last, k, "缺少注入前对照")
            if (root / "done").exists():
                assert max(controls) > t0, (last, k, "缺少恢复后对照")
        for k in range(1, spec.width):
            post = stamp(last, k, s, "posted")
            error = stamp(last, k, s, "collective.error")
            end = stamp(last, k, s, "collective.exit")
            assert post <= t0 <= error <= end, (last, k, s, "入队或退出时序错误")
            emit(step=s, rank=k, posted_to_exit_ms=(end-post)/1e6, trigger_to_exit_ms=(end-t0)/1e6)
    raise SystemExit

assert (root / "done").exists(), "作业未正常结束"
if a.what == "device":
    # 仅核验单次成功恢复的框架记录。底层通信器与同次修复仍需平台日志。
    assert cfg["mode"] == "synchronous"
    restarted, repaired = [], []

    def one(stream, rank, name):
        matches = [e for e in stream if e["event"] == name]
        assert len(matches) == 1, (rank, name, "记录数", len(matches))
        return matches[0]

    for key, stream in events.items():
        inventory = one(stream, key, "inventory")
        assert all("unmapped" not in g for g in inventory["registered"]), (key, "注册域缺映射")
        if cfg["uce_module"]:
            assert one(stream, key, "policy")["module"] == cfg["uce_module"], (key, "策略不匹配")
        markers = {"stop_device.begin", "restart_device.begin", "confirm_repair.begin",
                   "ack_stop_and_wait_device_ready.end"}
        if not any(e["event"] in markers for e in stream):
            continue
        restarted.append(key)
        stop = one(stream, key, "stop_device.begin")
        stopped = one(stream, key, "stop_device.end")
        start = one(stream, key, "restart_device.begin")
        ready = one(stream, key, "restart_device.end")
        ack = one(stream, key, "ack_stop_and_wait_device_ready.end")
        assert stop["device"] == start["device"] and ack["result"] == "True", (key, "设备未就绪")
        assert all(e["result"] in ("None", "0") for e in (stopped, ready)), (key, "停启返回异常")
        assert stop["ns"] <= stopped["ns"] <= start["ns"] <= ready["ns"] <= ack["ns"], key
        opts = start["options"]
        uce = any(e["event"] == "classify.end" and e["result"] == "UceTier.REPAIR" for e in stream)
        assert opts["rebuild_all_resources"] is True and opts["disable_tensor_unsafe_check"] is (not uce), key
        rebuild = [e for e in stream if e["event"] == "reconfig_transport.begin" and e["ns"] >= ack["ns"]]
        assert len(rebuild) == 1 and rebuild[0]["quorum"] > 1, (key, "缺少唯一的新通信域")
        complete = [e for e in stream if e["event"] == "reconfig_transport.end" and e["ns"] >= rebuild[0]["ns"]]
        assert len(complete) == 1, (key, "缺少通信域就绪记录")
        local = rebuild[0]["local"]
        assert all("unmapped" not in g for g in local), (key, "本地域缺映射")
        assert {g["pg"] for g in local} == set(inventory["axes"].values()) | set(inventory["fsdp"]), key
        if uce:
            repaired.append(key)
            marks = [one(stream, key, name + ".end")["ns"]
                     for name in ("confirm_repair", "verify_received", "finish")]
            assert ready["ns"] <= marks[0] <= ack["ns"] <= complete[0]["ns"] <= marks[1] <= marks[2], key
    assert restarted, "本次没有观察到设备停启"
    assert not cfg["uce_module"] or repaired, "未观察到 Tier 1 修复"
    emit(restarted=restarted, tier1=repaired, platform_records_required=True)
    raise SystemExit

if a.what == "latency":
    assert cfg["mode"] == "synchronous", "单事件时钟仅用于同步模式"
    if cfg["case"] == "observe":
        assert a.t0_ns and a.failed in range(spec.replicas)
        t0, failed = a.t0_ns, a.failed
    else:
        assert len(cfg["at"]) == 1, "单事件时钟需要恰好一次注入"
        [s] = cfg["at"]
        t0, failed = stamp(last, 0, s, "inject"), last
    phases, restored = [], set()
    def read(log, r, k, label):
        matches = re.findall(rf"^L0 {label} (.*?)monotonic_ns=(\d+)", log, re.M)
        found = [(fields, int(ns)) for fields, ns in matches if int(ns) >= t0]
        assert len(found) == 1, (r, k, label, "T0 后记录数", len(found))
        fields, ns = found[0]
        if label in ("quorum", "PG ready", "T4", "T5"):
            restored.add(int(dict(item.split("=", 1) for item in fields.split())["step"]) - int(label == "T5"))
        return ns

    for r, k in events:
        log = (root / f"protocol-{r}-{k}.log").read_text()
        stages = [read(log, r, k, x) for x in ("quorum", "PG ready", "T4", "T5")]
        if r == failed:
            stages = [read(log, r, k, x) for x in ("T1", "T2", "T3")] + stages
        assert sorted(stages) == stages, (r, k, "时序错乱", stages)
        phases.append(stages)
    assert len(restored) == 1, ("恢复版本或首次共同步不一致", restored)
    side = [x for x in phases if len(x) == 7]
    t1, t2, t3 = min(x[0] for x in side), max(x[1] for x in side), max(x[2] for x in side)
    t4, t5 = max(x[-2] for x in phases), max(x[-1] for x in phases)
    emit(restored_step=next(iter(restored)), t0_ns=t0, detect_ms=(t1-t0)/1e6, abort_ms=(t2-t1)/1e6, device_ms=(t3-t2)/1e6,
         max_pg_ms=max(x[-3]-x[-4] for x in phases)/1e6, max_after_pg_ms=max(x[-2]-x[-3] for x in phases)/1e6,
         wall_ms=(t4-t0)/1e6, resume_ms=(t5-t0)/1e6)
    raise SystemExit

first = cfg["load_step"] + 1 if cfg["from_job"] else 1
seq = list(range(first, cfg["steps"] + 1))
by_step = {s: [] for s in seq}
for (r, k), stream in events.items():
    returns = [e for e in stream if e["event"] == "return"]
    assert [e["committed"] for e in returns] == [e["step"] for e in returns] == seq, (r, k, "提交缺失或重复")
    for e in returns:
        by_step[e["step"]].append(e)
    if a.what == "state":
        assert cfg["digest"] and cfg["from_job"] and cfg["mode"] == "synchronous"
        base = rows(Path(cfg["from_job"]) / f"events-{r}-{k}.jsonl")
        base = [e for e in base if e["event"] == "return" and e["committed"] >= first]
        assert [e["committed"] for e in base] == seq
        for want, got in zip(base, returns, strict=True):
            diff = [key for key in want["state"].keys() | got["state"].keys()
                    if want["state"].get(key) != got["state"].get(key)]
            assert got["state"] and want["state"] == got["state"], (r, k, got["step"], diff)
if cfg["mode"] != "ordinary":
    for s, group in by_step.items():
        assert all(e["receipt"] and e["size"] == spec.replicas for e in group)
        assert len({e["receipt"] for e in group}) == 1, s
if a.what == "state":
    emit(ranks=len(events), compared_steps=seq)
else:
    assert cfg["case"] == "measure" and not cfg["from_job"] and a.warmup >= 1
    kept = [by_step[s] for s in seq if a.warmup < s < seq[-1] and s % cfg["interval"] != 0]
    cost = [max(e["end"]-e["start"] for e in group) for group in kept]
    assert cost, "预热后无可用稳态样本"
    ratio = None
    if cfg["mode"] != "ordinary":
        assert all(e["q"] == 1 for group in by_step.values() for e in group)
        ratio = 100 * sum(max(e["vote_ns"] for e in group) for group in kept) / sum(cost)
    emit(mode=cfg["mode"], profile=cfg["profile"], step_ms=summary([v/1e6 for v in cost]),
         mean_ms=sum(cost)/len(cost)/1e6, vote_ratio_pct=ratio,
         peak=max(e["peak"] for group in by_step.values() for e in group),
         reserved=max(e["reserved"] for group in by_step.values() for e in group))
```

</details>
