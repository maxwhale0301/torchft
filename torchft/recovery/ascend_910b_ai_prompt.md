# 给 910B 实验机 AI 的 TorchFT Step 快恢执行提示词

2026-12-15 · Codex · 单机 8 张 Ascend 910B · 同步恢复与弹性归队

> **在实验机上给 AI 的指令**　请完整阅读本文件和同目录的 [8 卡验收清单](ascend_910b_8p_checklist.md)，在当前已分配的 910B 机器上执行下面的任务。先核实分支、设备和运行环境，实际运行已具备条件的实验，逐项保留可复核的证据，最后用中文提交报告。完成预检后继续训练。遇到故障先保存第一次失败现场，再定位、复测并继续其他可独立执行的项目。禁止把计划、配置解析、CPU 结果或模拟 UCE 记成真机通过。

## 1. 目标与入口

请回答四个问题。

1. 默认 `synchronous` 模式下，失败步能否精确重放，已授权的写入能否只完成一次？健康副本是在等待、供源，还是发生了设备停启？
2. `elastic` 下，故障组显式离组后，健康组能否保持全局批量并继续提交？Lighthouse 能否在故障组就绪时协调同坐标 D2D，恢复最新版本后共同训练？
3. 在 `dp_shard=2, TP=2, EP=4` 等拓扑下，参数、专家偏置、优化器、学习率、样本、随机流、token 和检查点是否一致？
4. 哪些结论已通过 HCCL 实测？哪些仍需平台故障注入、真实 UCE 修复回执或独立的性能实验？

| 位置 | 用法 |
| --- | --- |
| [TorchFT](https://github.com/maxwhale0301/torchft/tree/feat/l0-step-recovery) 的 `feat/l0-step-recovery` | 读 [恢复协议](README.md)、[实验清单](ascend_910b_8p_checklist.md)。从这一份源码构建 Python、PyO3 与 Lighthouse |
| [torchtitan-npu](https://gitcode.com/max-whale/torchtitan-npu/tree/feat/torchft-l0-step-recovery) 的 `feat/torchft-l0-step-recovery` | 先读 `docs/feature_guides/torchft_step_recovery.md`。下列训练脚本路径均相对于这个仓库根目录 |
| `tests/integration_tests/step_recovery.py` | **唯一的矩阵启动入口**。看 `PROFILES`、`train_args`、`run_phase`、`verify`、`verify_recovery_times`。脚本自动启动 Lighthouse 和各组 torchrun，`--max-restarts=0` |
| `tests/integration_tests/step_recovery_probe.py` | 同步故障点、取数指纹、发布、存盘、传输和 ACK 取证 |
| `tests/integration_tests/step_recovery_elastic.py` | 弹性注入、延迟 READY、窗口分配、归队和 `verify_elastic`。两个探针由入口调度，不直接启动 |
| `tests/integration_tests/deepseek_v4.py`、`last_words_train_probe.py`、`loss_compare.py` | 同目录的 NPU override、状态摘要和 TensorBoard 读取工具 |
| `tests/unit_tests/extensions/torchft/` | `test_synchronous_training.py`、`test_backend.py`、`test_uce.py`、`test_parallelism.py` 供定位与设计单点对照。单测里的设备替身只用于模拟 |

## 2. 先确认资源与两仓版本

- 先看调度分配和 `npu-smi info`，确认独占、无其他作业、卡健康。保留平台分配的物理卡号及顺序。若只分配到 4 或 6 张卡，仅运行所需卡数足够的项目，8 卡项目列为阻塞。一次只跑一例，避免端口和显存冲突。用例执行中超时可能触发 `stop_device`，不能借用其他作业的卡。
- 记录驱动、固件、CANN、HCCL、算子包版本和拓扑，按本机已有环境加载 CANN。核对主机名正反向解析、本地回环、代理绕行、端口与可用磁盘。每组占用从 `HCCL_IF_BASE_PORT + 16 × 组号` 起的 16 个端口，默认第一段 61000–61015。三组时还需要第三段。torchrun、TCPStore、Lighthouse 另用动态端口。
- 使用独立 Python 3.12 环境，检查 Rust stable、Cargo、protoc 和 `cann_ops_transformer` 等现场算子。配套版本见训练仓 `requirements.txt`，当前为 PyTorch 与 torch_npu 2.14.0、TorchTitan 0.3.0、triton-ascend 3.2.1。不要在共享环境强制重装依赖。不要使用 CPU 导入桩。
- 以下命令在**同一 Bash 会话**使用。若已取得干净的配套源码，可直接设置 `TORCHFT_SRC`、`TITAN_SRC` 为其绝对路径。否则在空目录克隆。不要重置或覆盖其他人的工作树。设置 `EVIDENCE_ROOT` 为容量足够、训练进程可写且支持符号链接的目录。按现场授权设置 `ASCEND_RT_VISIBLE_DEVICES`，例如独占物理卡 0 至 7 时为 `0,1,2,3,4,5,6,7`。

```bash
set -euo pipefail
: "${EVIDENCE_ROOT:?请先设置实验输出根目录}"
: "${ASCEND_RT_VISIBLE_DEVICES:?请先核对并设置获分配的卡号列表}"
export ASCEND_RT_VISIBLE_DEVICES TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-61000}"
EVIDENCE_ROOT="$(cd "$EVIDENCE_ROOT" && pwd -P)"
OUT="$(mktemp -d "${EVIDENCE_ROOT%/}/torchft-910b-XXXXXXXX")"
export OUT
printf '本次证据目录 %s\n' "$OUT"
npu-smi info | tee "$OUT/npu-before.log"
df -h "$OUT" | tee "$OUT/disk-before.log"
mkdir -p "$OUT/src"
if [[ -z "${TORCHFT_SRC:-}" ]]; then
    TORCHFT_SRC="$OUT/src/torchft"
    git clone --single-branch -b feat/l0-step-recovery https://github.com/maxwhale0301/torchft.git "$TORCHFT_SRC"
fi
if [[ -z "${TITAN_SRC:-}" ]]; then
    TITAN_SRC="$OUT/src/torchtitan-npu"
    git clone --single-branch -b feat/torchft-l0-step-recovery https://gitcode.com/max-whale/torchtitan-npu.git "$TITAN_SRC"
fi
export TORCHFT_SRC TITAN_SRC
for repo in "$TORCHFT_SRC" "$TITAN_SRC"; do
    git -C "$repo" status -sb
    git -C "$repo" log -1 --format='%H %ci %s'
done | tee "$OUT/sources.log"
git -C "$TORCHFT_SRC" merge-base --is-ancestor 49460eca5f0c25b005cf580db9e1498901907638 HEAD
git -C "$TITAN_SRC" merge-base --is-ancestor add5f156d82be25e3e57b5d5b20ebe5f644f5c64 HEAD
cd "$TITAN_SRC"
test -s tests/assets/c4_test/data.json
test -s tests/assets/deepseek_v3/tokenizer.json
test -s tests/integration_tests/step_recovery_elastic.py
test -s "$TORCHFT_SRC/src/recovery/elastic.rs"
python --version
rustc --version
cargo --version
protoc --version
```

两个 SHA 是包含弹性功能的最低基线，报告中写实际检出的完整 SHA。浅克隆缺少祖先时先补齐相应分支历史。无外网时可用同版本离线 Git bundle、wheel 和镜像，记录来源与差异。若有本地改动，另取干净检出作为首次对照。不要切到参考分支或用旧发布包代替新协议。

若环境尚未安装配套依赖，在隔离环境内执行下一段。已准备好的机器也需核对 wheel 的来源。训练仓的 `[torchft]` extra 会装旧版，不能用于本实验。切换 TorchFT 代码后重新构建，避免旧的 `.so` 和当前 Python 文件混用。

```bash
cd "$TITAN_SRC"
python -m pip install -r requirements.txt
python -m pip install -e . tensorboard psutil 'opentelemetry-api>=1.39.0' 'opentelemetry-sdk>=1.39.0' 'opentelemetry-exporter-otlp-proto-http>=1.39.0'
python -m pip install --no-cache-dir --no-deps --force-reinstall "$TORCHFT_SRC"
```

在训练仓根目录确认实际导入位置和协议。若 `PYTHONPATH` 有其他源码，先排除冲突。首次训练前核对预热与正常阶段耗时，见第 6 节。

```bash
cd "$TITAN_SRC"
python -m pip list --format=freeze > "$OUT/packages.txt"
python - <<'PY' | tee "$OUT/preflight.log"
import os
import sys
from pathlib import Path
import torchtitan_npu
from torchtitan_npu.models.deepseek_v4.config_registry import deepseek_v4_flash
assert deepseek_v4_flash().model_spec is not None
assert "torchft.recovery" not in sys.modules
from torchtitan_npu.extensions.torchft import activate
activate()
import torch
import torch_npu
import torchft
from torchft import _torchft
from torchft.recovery import ElasticStateAdapter, PROTOCOL_VERSION
assert _torchft.RECOVERY_PROTOCOL_VERSION == PROTOCOL_VERSION == 1
assert _torchft.ELASTIC_RECOVERY_PROTOCOL_VERSION == 1
cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
assert len(cards) == len(set(map(int, cards))) and all(c.isdecimal() for c in cards), cards
assert Path(torchtitan_npu.__file__).resolve().is_relative_to(Path(os.environ["TITAN_SRC"]).resolve())
print("Python", sys.executable, "torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("Titan NPU", torchtitan_npu.__file__, "TorchFT", torchft.__file__, "PyO3", _torchft.__file__)
print("elastic/1", ElasticStateAdapter.__name__, "cards", cards, "visible", torch_npu.npu.device_count())
assert torch_npu.npu.device_count() >= len(cards)
PY
```

## 3. 顺序执行自动矩阵

从 4 卡小模型开始，先排除通用环境问题。**首个 8 卡必测项是 `tp2_ep4`**，先同步再分别做两种弹性注入。每例都在新目录先解析配置、检查运行时，再顺序跑真实 `baseline` 和 `fault`。入口用 `--dump_folder`，下游训练参数由脚本生成。不要外套 torchrun、另起 Lighthouse 或在同一目录重跑。`--timeout 1700` 是每个训练阶段的总上限。

```bash
run_910b_case() (
    set -euo pipefail
    cd "$TITAN_SRC"
    # 子 shell 隔离用例变量。异常退出时 EXIT 处理仍能读取原始目录和注入点。
    profile="$1"
    point="${2:-sync}"
    d="$(mktemp -d "$OUT/${profile}-${point}-XXXXXXXX")"
    printf '用例目录 %s\n' "$d"
    trap 'rc=$?; printf "%s\t%s\t%s\t%s\n" "$profile" "$point" "$rc" "$d" >> "$OUT/exit-codes.tsv"' EXIT
    local cmd=(python -m tests.integration_tests.step_recovery
        --profile "$profile" --steps 6 --timeout 1700 --dump_folder "$d")
    case "$point" in
        sync)
            marker="L0 PASS $profile,"
            result=recovery_times.json ;;
        pre_dirty|post_dirty)
            cmd+=(--recovery-mode elastic --elastic-fault "$point")
            marker="L0 elastic PASS $profile $point,"
            result=elastic_recovery.json ;;
        *) echo "未知注入点 $point" >&2; exit 2 ;;
    esac
    printf '%q ' "${cmd[@]}" > "$d/command.txt"
    printf '\n' >> "$d/command.txt"
    "${cmd[@]}" --dry-run |& tee "$d/dry-run.log"
    "${cmd[@]}" --check-runtime |& tee "$d/preflight.log"
    "${cmd[@]}" |& tee "$d/run.log"
    grep -F "$marker" "$d/run.log"
    test -s "$d/$result"
    cat "$d/$result"
)
```

在核对卡数和独占状态后执行。每例完成即查看报告、退出码、各组日志和剩余空间。

```bash
run_910b_case small
run_910b_case tp2_ep4
run_910b_case tp2_ep4 pre_dirty
run_910b_case tp2_ep4 post_dirty
```

上述用例具备有效结论后，继续跑剩余矩阵。按卡数分别归档。完整矩阵为 9 个同步用例和 8 种多副本拓扑各 2 个弹性用例，共 25 例，其中 16 例为 8 卡。`single` 没有 D2D 源，不参加弹性实验。

```bash
for p in flash cp2_ep4 efsdp hsdp single workers triple; do
    run_910b_case "$p"
done
for p in flash cp2_ep4 efsdp hsdp small workers triple; do
    run_910b_case "$p" pre_dirty
    run_910b_case "$p" post_dirty
done
npu-smi info | tee "$OUT/npu-after.log"
cat "$OUT/exit-codes.tsv"
```

| profile | 副本 × 每组卡数 | 重点核对 |
| --- | --- | --- |
| `small` | 2 × 2 | 调试模型、DCP 第 1 步续训、同一窗口重放 |
| `tp2_ep4` | 2 × 4 | TP2、稠密 FSDP2、EP4、E-FSDP1、GBS 8。检查 TP 路由计数和同坐标 D2D |
| `flash` | 2 × 4 | 稠密 FSDP4、EP4、GBS 16，核对持久专家偏置和显存峰值 |
| `cp2_ep4` | 2 × 4 | CP2、dp_shard2、稠密 FSDP4、EP4，防止重复计入 token |
| `efsdp` | 2 × 4 | 稠密 FSDP4、EP2、E-FSDP2，防止相同形状的不同分片错配 |
| `hsdp` | 2 × 4 | 组内复制 2、分片 2、EP2，检查组内和跨组规约次数 |
| `single` | 1 × 8 | 只验证干净重试和原证补完。无源脏状态退出另测 |
| `workers` | 2 × 2 | 每个对应加载器 2 个 worker，核对预取、已消费快照和重放指纹 |
| `triple` | 3 × 2 | 单组离开后还有两个完整组，检查多源、逻辑 rank 重排和归队 |

首个失败会停止当前命令块。保留并记录 `OUT`、环境变量和失败目录。排查后在同一环境重新定义函数，复测时只调用失败的用例，函数会新建目录。若故障只影响某个拓扑，继续其余独立用例。设备错误后先确认任务退出、设备和端口恢复，再启动下一例。禁止清理其他任务或为得到 PASS 直接放宽验证器。没有资源时列出被阻塞的用例与原因。

## 4. 按事件查证恢复行为

**通过条件**　正式训练返回 0、有对应 PASS 标记、报告与每个 rank 的证据齐全，并满足下述检查。`--dry-run`、`--check-runtime` 只证明各自的检查。每例从头做 6 步基线，再由独立的故障阶段链接基线第 1 步全量 DCP 和各副本游标，从第 2 步继续。比较同一阶段内故障前后的进程 PID。两阶段的 PID、run ID 和证书本来就会变化。

### 4.1 默认同步

以两组 A、B 为例。A 使用可见列表前半，B 使用后半。多组时注入目标是最后一组。表中步号指目标步，若基步为 K，则故障轮计算的是 K+1。

| 目标步 | 探针注入 | 日志与应有行为 |
| --- | --- | --- |
| 2 | B rank 0 投票前抛错 | `RETRY_SAME_STEP + KEEP_STATE`。全体保留 S1、复位瞬态、重放原批，无额外权重传输 |
| 3 | B rank 0 投票前污染参数 | `RETRY_SAME_STEP + RESTORE_S_K`。B 全组从干净源恢复 S2，各 rank 用自己的游标与 RNG 重做第 3 步 |
| 4 | B 所有 rank 在已授权后丢回复 | 对账原轮，`FINISH_LOCAL + KEEP_STATE`。封存完整、全组允许补完时只写一次，恢复确认版本为 S4 |
| 5 | B rank 0 在优化器写入后、LR 推进前失败 | `CONTINUE_NEXT_STEP + RESTORE_S_K1`。A 发布并供给 S5，B 采用本地终点，不能再执行一次更新 |
| 6 | 无注入 | 继续正常提交，核对故障与基线的逐 rank 状态 |

- 查 `recovery_times.json`。双副本应依次出现 `(quorum, restored_step, next_commit)` 为 `(2,1,2) (3,2,3) (4,4,5) (5,5,6)`。`single` 只在 2、4 步注入，期望 `(2,1,2) (3,4,5)`。
- 双组故障阶段每 rank 的 `published` 与 `saves` 都是 `[2,3,4,5,6]`，尝试次数为 `[2,2,1,1,1]`。A 的 `heals=[]`，B 为 `[1,2,5]`，第一项是启动同步。各尝试与同物理 rank 的无故障样本对齐，比较模型、优化器、调度器、RNG、游标、有效 token、指标和计数。跨组只比相同坐标的持久分片。
- 健康组可以完成原证允许的写入，随后在会合点等恢复确认。核对 `L0 plan=`、`L0 quorum`、`L0 PG ready` 和 T4。等待、暂停供源分片的更新、停卡是三件事，分别用日志或运行时证据判定。

### 4.2 弹性归队

- `pre_dirty` 在第 2 步令**首组 A** 的 rank 0 票前污染。原轮拒绝，幸存组重新分派完整窗口并重算第 2 步，随后继续第 3 步。双组时 B 保持物理卡，逻辑副本号变成 0。
- `post_dirty` 在第 2 步令**末组 B** 的 rank 0 更新后、调度器前中断。保留已经获准的第 2 步，由 A 发布，再以缩容成员完成第 3 步。不能把已授权的第 2 步重算。
- 看 `elastic_recovery.json` 里的 `failed_replica`、`survivors`、`rejoined_step=M`、`skipped_checkpoints`、`max_absolute_error` 和 `ready_to_ack_ms`。探针特意等所有幸存组的 rank 0 已提交第 3 步才允许故障组发 READY。要求 `3 ≤ M < 6`。故障组每个 rank 只接收一次 S_M，归队从 M+1 起全员训练。检查健康组通信代次 1→2→3，故障组 1→3。供源至 ACK 期间不能覆盖源分片。
- 逐步比对 `attempts.window`、`used`、`tokens`、提交与发布记录。`tp2_ep4` 正常每组算 2 个累积单元，缩容后健康组算 4 个，GBS 仍为 8。故障组追读本地数据期间不得补算、补写或补发指标。第 2 到 M−1 步跳过整套 DCP，从 M 恢复各副本游标保存。末步要有完整 DCP。
- 对照同模式基线检查样本摘要、游标、LR、token、loss 与 grad norm。脚本对后两项使用 `math.isclose(rel_tol=1e-3, abs_tol=1e-5)`，同一次运行内对应持久分片必须一致。记录最大实际误差。弹性改变规约顺序和每卡工作量，不承诺跨运行的模型或 RNG 逐位相同。

## 5. 将自动注入与专项实验分开记录

上面的真实训练会使用 NPU、HCCL 和分片传输，异常与丢回复来自软件探针。下面的专项不会由那 25 例自动产生。先检查现场是否具备独立测试入口和已获授权的受控环境。无相应工具、资格或回执时标记 `BLOCKED` 并列明缺口，继续能做的项目。不要用伪造回执、共享设备停卡或破坏线上作业来补证据。

| 专项 | 操作与验收 |
| --- | --- |
| 计算面穿刺 | 以 `tp2_ep4` 为主，一次只注入一个点。从同一 DCP 比较首批取数后、forward、分块 loss / backward、FSDP 规约、EP 交换、裁剪、偏置写入、优化器与调度器之间的中断。重点查 FSDP 根与重分片策略、剩余梯度、MoE 计数、AuxLoss、样本前缀、RNG 和有效更新次数。分清所有 rank 对齐抛错与单 rank 阻塞 |
| HCCL 真实阻塞 | 分别测组内 FSDP all-gather / reduce-scatter、EP dispatch / combine 和跨组规约。分开注入健康侧已经封存和仍在通信两种时机。按首报卡、同组其他卡、完整健康组记录 CPU 通知、停止发起、退栈、停卡、恢复、双边重配和探针。确认旧 Work 或定时器不能写新状态 |
| 纯通信原地重启 | 默认 `allow_hccl_restart=False`。若已停卡且未获准重启，应退出。仅在现场证明 HBM 可信、旧写已排空且通信域可恢复时，用独立配方验证 `--fault-tolerance.allow-hccl-restart`、`stop_device`、`restart_device` 与 `resume_hccl_comm`。该选项不启用 UCE |
| 负例与恢复确认 | 分开测查证未知、过期投票或 ACK、双组均脏、单组脏且无源、错误分片坐标、别名覆盖不完整、传输中断、恢复期二次异常、预算耗尽、默认连续第 4 次失败和控制面丢失。分别延迟发送端和接收端 ACK，确认放行不能提前。核实具体拒绝原因、无污染发布和最后完整 DCP，单凭非零退出码无法判为通过 |
| 弹性边界 | 另设下限等于启动组数、末步仍有离组者、仅心跳失联、旧 READY、两个组先后归队。低于下限或最终会合要等待，失联不能直接缩容，不能在没有可信源时前滚。独立配方中 `group_size`、`min_replica_size`、Lighthouse `min_replicas` 均取初始组数，所有组使用相同的正终步，仅 `elastic_min_replicas` 控制恢复下限 |
| 兼容与断点续训 | 在独立进程检查普通配方、旧 TorchFT 配方和显式 L0 各自的 owner、导入和可用性。用相同模式与数据布局加载完整 DCP，对照后续窗口和计数，验证孤立游标、模式或批量布局不匹配时的拒绝路径。PP 全流水线需要独立配方，当前 9 个 profile 都是 PP1 |

启动器只接受第 3 节所示的矩阵参数及其 `--help` 中的选项。独立实验使用训练仓的 `train_args`、`run_phase` 和已有探针作为参考，在隔离的实验副本中保留命令和临时改动的 diff。**不要把训练层配置直接追加给矩阵入口**。先记录原始分支结果。故障复现、诊断修改和修复后复测分别存档，不改原验收阈值，不擅自推送代码。

### 本次分支需要特别复核的三个边界

先检查实际检出版本中是否已有下面的断言。最低基线的通用用例通过，不能代替这三项专项结论。

1. **同一步的旧票**。查 `src/recovery.rs::CommitStore::lookup` 与 `torchft/recovery/manager_ex.py::_validate_certificate`。令第一轮明确拒绝，完成双方 ACK 后第二轮对同一目标步签证。用第一轮完整身份迟到查证，应仍为闭票无证，第二轮才能读到自己的证书。分别记录服务端返回与客户端是否拒绝错证。该项可在 CPU 先测，参考 Rust 用例 `rejected_round_is_fenced_until_bilateral_recovery_ack`。
2. **上一轮 D2H 与本轮停卡**。查 `trainer/trainer.py` 和 `trainer/step.py` 中 `maybe_wait_for_staging` 的真实位置。开启异步 staging 的独立实验先记录 D2H 完成、启动监视和首次可能停卡的顺序。若设备读写可能重叠，先报告风险，未能证明旧读结束前不要做真实停卡注入。
3. **多个 FSDP 根**。核对 `adapter/fsdp.py::IterationState.reset`。若外层为普通容器而稠密、专家子树各自是根，验证中断后两个根都复位，重试首个消费者看到正确策略和梯度。可先用 `tests/unit_tests/extensions/torchft/test_fsdp.py` 对照，再验证实际模型结构。

### 真实 UCE 单列

1. 先按实验清单 §4.2 检查平台的单卡信号与回执，再测双卡通信，最后才做目标 8 卡实验。事先记录版本、授权范围、注入样本量、复发窗口与验收阈值。记录每次设备、事件、受损范围、故障前后 PID 和修复结果。保留默认 NPUCachingAllocator。
2. 默认没有真实 UCE 原地修复准入。读取训练仓 `torchtitan_npu/extensions/torchft/backend/{hccl,uce}.py`。现场需要在首次会合前绑定 `trainer.ft_manager.backend.bind_qualified_uce(policy)`，分别取得 `classify_memory`、`repair_confirmed` 和 `refresh_and_verify_remaining` 的证据。没有绑定或证据不足时按退出路径验收。
3. Tier 0 仍查原证与持久状态。Tier 1 票前恢复 S_K 后重算，票后只取已发布目标，分别验证同一次事件底层修复、`disable_tensor_unsafe_check=False`、存储字节全覆盖、重载后的 unsafe 状态、额外存活分配和通信探针。仅 `check_uce_in_memory` 返回值或设备重启成功不足以判定内存已恢复。
4. Tier 2、复发超限、覆盖不完整、残留 unsafe、修复未确认或通信恢复失败时，应退出且不能供源。Tier 3 无信号静默错误需单独检测。进程被杀和调度重启单列。只有原 PID 存活、状态一致且到达 T5 才计入 Tier 1 原地成功，分母保留事先选入的超时、失败和退出样本。

## 6. 时延、吞吐与数值

- 每例记录最慢 rank、健康组等待、各阶段耗时、有效传输字节数与 HBM 峰值。基于同机单调时钟对齐 T0 实际故障、T1 检测、T2 故障组退出旧轮、T3 设备就绪、quorum、PG ready、T4 全员确认和 T5 恢复版本后的首次有效提交。实际 hang 另取现场事件作 T0。若缺少时间戳，报告缺失项，不能用 0 补齐。
- 同步报告的 `wall_ms` 为最早 T0 到最晚恢复确认，`resume_ms` 到后续提交返回。正常侧剩余计算不超过故障侧耗时时，检查 `T4−T0 ≤ 30 s` 和 `T5−T0 ≤ 30 s + 正常单步耗时`。预算按检测 3 s、打断 2 s、设备与重进 10 s、PG 3 s、传输与 ACK 10 s、预留 2 s 分析。验收脚本检查顺序，时延达标要另算。
- 弹性分别报告独立提交步数、离组时长、READY 到边界等待、重配、D2D、数据追赶和确认。`ready_to_ack_ms` 包含等待与探针开销。传输及 ACK 的 10 s 预算含本地数据追赶。不能把同步 30 s 直接套到整个离组期。
- 预热监视默认 90 s，稳态默认 3 s，针对被监视的阶段。先核实正常尾延迟，区分正常慢步与故障。无探针性能测量另起对照，固定拓扑、GBS、数据和配置，记录预热与采样步数、单步 p50/p95/max、吞吐、授权开销和 HBM。授权增量目标小于 1%，须有可比的对照和计算口径。必要时按字节设置 `TORCHFT_RECV_CHUNK_BYTES`，默认 1000 MiB，范围 1 MiB 至 16 GiB，各进程一致，分别保存结果。
- 6 步探针有额外状态回读，不能证明稳态性能或长期收敛。另用同一代表性数据分别跑原配方与 L0，核对跨组专家负载合计带来的偏置、loss 曲线和收敛变化。不要混用同步和弹性基线。

## 7. 交付报告与排障线索

在 `$OUT/report.md` 保存中文报告和以下两张表，最后给出报告绝对路径、关键结果、最早失败证据和待补项。用 `PASS / FAIL / BLOCKED / NOT_RUN` 分开标记，每种状态给出数量。预期退出用例单列。功能通过、时限达标、真机 UCE 和性能四项分别下结论。

| 用例与目录 | 模式 / 拓扑 / 卡号 | 基线与故障退出码 | 证据及逐步差异 | 功能结论 | 时限结论 |
| --- | --- | --- | --- | --- | --- |
| 每次运行一行 |  |  |  |  |  |

| 注入点、组、rank、PID | 原轮、证书与计划 | 健康组等待 / 停卡 / 独立提交 | 恢复版本与 D2D 字节 | T0 至 T5 / 最慢 rank | 后续状态与结论 |
| --- | --- | --- | --- | --- | --- |
| 每个事件一行 |  |  |  |  |  |

- 附两仓 SHA、环境版本、命令、卡号映射、`exit-codes.tsv`、各例 `command.txt` 和运行日志。阶段退出码若未由脚本单独暴露，记录实际可见的总退出码、最后成功阶段和缺失证据，不能推测。
- 保留 `baseline/` 与 `fault/` 内的 `launch.json`、`replica-*.log`、`logs-*/`、每个 `replica-*-rank-*.json`、TensorBoard 事件、全量 `checkpoint/step-{1,6}` 和 `checkpoint/ft-replicat-*/step-*`，以及现场 CANN/HCCL 与设备事件。故障阶段第 1 步使用绝对符号链接，搬迁后要验证指向同一次基线。不要只保留 PASS 行。
- 同一轮用 run ID、基步、attempt epoch、quorum、commit ID 和组内 rank 串联事件。定位控制面看 [ManagerEx](manager_ex.py)、[Runner](runner.py)、[原轮裁决](../../src/recovery.rs)、[弹性会合](../../src/recovery/elastic.rs)、[传输](transport.py) 与 [预算](budget.py)。训练端看 `torchtitan_npu/extensions/torchft/` 下的 `adapter/`、`backend/`、`trainer/` 和 `ft_manager.py`。
- 失败时给出最早异常原文和文件行号、最后一致步、最小复现命令、影响范围、证据支持的原因及复测结果。若只剩控制面连锁超时，回查首报卡和其他组更早的错误。所有阻塞项写明缺少的设备、权限、软件包或回执。将未能在本机验证的结论留空或标成未验。
