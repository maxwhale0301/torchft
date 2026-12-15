# 单机 8 卡 Ascend 910B Step 恢复实验清单

需要在机器上逐项验收 P0/P1 时，请使用[910B 实验手册和可提取脚本](ascend_910b_validation.md)。其中列明了完整计时与设备实验所需的配套版本。

2026-12-15，Codex。适用 [TorchFT 恢复协议 v1 和 elastic/1](README.md) 及配套 torchtitan-npu 训练端。以下均为待验项。

先跑 **`tp2_ep4`**。8 卡分为 A、B 两个副本，A 使用可见卡列表的前 4 张，B 使用后 4 张。先按第 1 至 3 节核对默认同步恢复，再按第 6 节分别验证弹性缩容和 D2D 归队。两种模式各自生成无故障基线，保存整个输出目录。

| 范围 | 操作 | 能得出的结论 |
| --- | --- | --- |
| 第 1 至 3 节 | 运行现有双阶段探针，实际执行模型、HCCL 与 D2D，软件注入异常和丢回复 | 指定拓扑的重放、查证、传输和后续训练是否正确 |
| 第 4 节 | 使用独立的受控任务验证通信阻塞、拒绝恢复和真实 UCE | 进程是否存活、是否真的停卡和修复、是否应退出 |
| 第 5 节 | 汇总证据，另测无探针基线 | 恢复时延、正常路径开销和数值影响 |
| 第 6 节 | 只对弹性模式分别注入票前污染和票后部分写入 | 健康组能否继续提交，故障组能否恢复最新发布版本后共同训练 |

## 1. 上机准备

- [ ] 独占 8 张空闲 910B，核对 `npu-smi info`、卡号和拓扑。加载匹配的驱动、固件、CANN、HCCL、算子包，检查 `cann_ops_transformer`。记录版本、主机名、时间和卡号映射。
- [ ] 确认本机地址、主机名正反向解析和代理绕行正常。默认两组 HCCL 端口段为 61000–61015 和 61016–61031。控制面和 torchrun 还会在本机申请动态端口。
- [ ] 确认输出盘能存放两阶段 checkpoint、日志和 TensorBoard 事件，文件系统支持符号链接。先量正常阶段尾延迟。训练端监视单个计算、通信和更新阶段，预热 90 秒，稳态默认 3 秒。**超时可能调用 `stop_device`**。正常阶段已超限时先记录配置与耗时，避免误判故障。
- [ ] 准备独立 Python 3.12 环境、Rust stable、Cargo、`protoc`。参考组合为 PyTorch 2.14.0、torch_npu 2.14.0、TorchTitan 0.3.0 和 triton-ascend 3.2.1。确认训练仓具备 `tests/assets/c4_test` 和 `tests/assets/deepseek_v3`。

### 取得配套源码并安装

从本仓 `feat/l0-step-recovery` 根目录开始，后续代码块使用同一 Bash 会话。TorchFT 同步协议基线为 `a3f476d`。训练入口在单独的 torchtitan-npu 仓，分支为 `feat/torchft-l0-step-recovery`。已有工作树时可先设置 `TITAN_SRC`。只有离线包时，解压 `torchft-step-recovery-910b-v4.tar.gz` 后将 `TITAN_BUNDLE` 设为其中 `torchtitan-npu.bundle` 的绝对路径。脚本只在目标目录不存在时克隆。v2 只支持同步，v3 加入可选弹性模式。以下实验使用配套 v4 源码或包含相同修改的两个分支，以覆盖原轮查证隔离、训练状态复位及第 5 节的完整计时。

```bash
set -euo pipefail
export TORCHFT_SRC="$(git rev-parse --show-toplevel)"
export TITAN_SRC="${TITAN_SRC:-$(dirname "$TORCHFT_SRC")/torchtitan-npu-step-recovery}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
if [[ ! -e "$TITAN_SRC" ]]; then
    git clone --single-branch -b feat/torchft-l0-step-recovery \
        "${TITAN_BUNDLE:?请指定 torchtitan-npu.bundle 的绝对路径}" "$TITAN_SRC"
fi
git -C "$TORCHFT_SRC" merge-base --is-ancestor a3f476d53626450e6e8ebeb5f68eafb4626b01e0 HEAD
cd "$TITAN_SRC"
git merge-base --is-ancestor 24a11c6b52c444a22de55faa78afa398340dc9a3 HEAD
test -f tests/integration_tests/step_recovery.py
test -d tests/assets/c4_test
test -d tests/assets/deepseek_v3
rustc --version
protoc --version
python -m pip install -r requirements.txt
python -m pip install -e . tensorboard psutil
python -m pip install --no-cache-dir --force-reinstall --no-deps "$TORCHFT_SRC"
python -m pip install 'opentelemetry-api>=1.39.0' 'opentelemetry-sdk>=1.39.0' 'opentelemetry-exporter-otlp-proto-http>=1.39.0'
```

使用本仓编译的扩展。训练仓的 `[torchft]` extra 会安装旧版，避免覆盖当前 wheel。检查 `PYTHONPATH` 中没有其他 TorchFT 检出。后续命令在训练仓根目录执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-61000}"
export RUST_LOG=info
export OUT="$(mktemp -d "$PWD/l0-910b-8p-XXXXXXXX")"
printf '证据目录 %s\n' "$OUT"
npu-smi info | tee "$OUT/npu-before.log"
git -C "$TORCHFT_SRC" rev-parse HEAD > "$OUT/torchft.commit"
git rev-parse HEAD > "$OUT/torchtitan-npu.commit"
python -m pip list --format=freeze > "$OUT/packages.txt"
python - <<'PY' | tee "$OUT/imports.log"
import os
import sys
import torchtitan_npu
from torchtitan_npu.models.deepseek_v4.config_registry import deepseek_v4_flash

cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
assert len(cards) == len(set(cards)) == 8 and all(c.isdecimal() for c in cards), cards
assert deepseek_v4_flash().model_spec is not None
assert "torchft.recovery" not in sys.modules
from torchtitan_npu.extensions.torchft import activate
activate()
from torchft import _torchft
from torchft.recovery import PROTOCOL_VERSION
assert _torchft.RECOVERY_PROTOCOL_VERSION == PROTOCOL_VERSION == 1
print("PyO3", _torchft.__file__, "A", cards[:4], "B", cards[4:])
PY
```

## 2. 执行默认同步模式的自动实验

每个命令依次进行参数检查、运行时预检、无故障训练和注入训练。脚本自行创建 Lighthouse 和每组 torchrun，`--max-restarts=0`。`--dry-run` 只检查配置，`--check-runtime` 另查算子替换及可见设备。只有正式执行后出现 `L0 PASS` 且返回码为 0 才通过功能验证。`--timeout` 是每个训练阶段的秒数上限，恢复时限另见第 5 节。

```bash
run_910b_step_case() (
    set -euo pipefail
    local profile="$1"
    local folder="$OUT/$profile"
    mkdir "$folder"
    local cmd=(python -m tests.integration_tests.step_recovery
        --profile "$profile" --steps 6 --timeout 1700 --dump_folder "$folder")
    "${cmd[@]}" --dry-run |& tee "$folder/dry-run.log"
    "${cmd[@]}" --check-runtime |& tee "$folder/preflight.log"
    "${cmd[@]}" |& tee "$folder/run.log"
    grep -F "L0 PASS $profile," "$folder/run.log"
    cat "$folder/recovery_times.json"
)
run_910b_step_case tp2_ep4
```

首项通过后再顺序执行其余五项。同一目录不可复跑。若需复测，保留原始失败证据并创建新的 `OUT`。

```bash
for profile in flash cp2_ep4 efsdp hsdp single; do
    run_910b_step_case "$profile"
done
npu-smi info | tee "$OUT/npu-after.log"
```

| 勾选 | profile | 副本 × 卡 | 组内 dp_replicate / dp_shard / CP / TP / EP | GBS | 额外判据 |
| --- | --- | --- | --- | ---: | --- |
| ☐ | `tp2_ep4` | 2 × 4 | 1 / 2 / 1 / 2 / 4 | 8 | 稠密 FSDP2、EP4、E-FSDP1。核对 TP 路由计数、同坐标 D2D 和专家偏置 |
| ☐ | `flash` | 2 × 4 | 1 / 4 / 1 / 1 / 4 | 16 | 稠密和专家参数均跨 4 卡，检查梯度平均和每卡峰值 |
| ☐ | `cp2_ep4` | 2 × 4 | 1 / 2 / 2 / 1 / 4 | 8 | CP 折入稠密 FSDP4，样本和有效 token 分母不重复计算 |
| ☐ | `efsdp` | 2 × 4 | 1 / 4 / 1 / 1 / 2 | 16 | E-FSDP2，区分相同形状的不同专家分片 |
| ☐ | `hsdp` | 2 × 4 | 2 / 2 / 1 / 1 / 2 | 16 | 组内复制规约与跨副本规约各生效一次 |
| ☐ | `single` | 1 × 8 | 1 / 8 / 1 / 1 / 8 | 16 | 只有一个副本，验证干净重试和查回授权，不能从其他组取数 |

各档均使用 DeepSeek-V4 Flash、MTP 1 层、序列长 256、两次梯度累积、种子 42。PP 为 1。稠密分片宽度为 `dp_shard × CP`，E-FSDP 宽度为 `dp_shard × CP × TP / EP`。`small`、`workers`、`triple` 分别占 4、4、6 张卡，未计入 8 卡结果。

## 3. 逐步验收与健康副本行为

`baseline` 从头运行 6 步。`fault` 用新的 Lighthouse 和 run ID，链接基线第 1 步的完整 DCP 及各副本的本地游标，从第 2 步续训。两阶段的进程不同。判断原地恢复时，比较 **同一阶段内** 注入前后的 PID。下表中的步号是训练日志的目标提交步，管理器记录的 `base_step` 是此前的已提交步 K。

| 勾选 | 目标步和注入点 | A 组动作 | B 组动作 | 全体恢复确认时的版本 |
| --- | --- | --- | --- | --- |
| ☐ | 2，B rank 0 计算后、投票前抛错 | 保留 S1，丢弃本轮梯度 | 保留 S1，恢复本地起点 | S1。两组各自重放原来的两个微批，不传权重 |
| ☐ | 3，B rank 0 投票前污染本地参数 | 保留 S2，按相同组内 rank 发分片 | 全组 D2D 恢复 S2，各自回到本地起点 | S2。两组重做第 3 步 |
| ☐ | 4，B 所有 rank 在真实授权后丢回复 | 完成原授权并发布 S4 | 查原轮证书，输入已封存且全组可补完时只更新一次 | S4。不重取数据，不传权重 |
| ☐ | 5，B rank 0 在优化器写入后、调度器前抛错 | 完成并发布 S5，保持分片不变并供源 | 全组接收 S5，应用自己的数据和 RNG 终点 | S5。禁止再次执行第 5 步的优化器或调度器 |
| ☐ | 6，不注入 | 与 B 一起正常提交 | 与 A 一起正常提交 | 无新增恢复。第 6 步各项状态与基线一致 |

`single` 仅注入第 2、4 步，故障在唯一副本内发生。单副本无源的脏状态退出需另测。

- [ ] 双副本在 `fault` 中的 8 份 `replica-*-rank-*.json` 均有 `published = saves = [2,3,4,5,6]`，逐步尝试次数为 `[2,2,1,1,1]`。每次重复尝试的微批指纹与自身基线一致。不同副本可读取不同数据。
- [ ] A 每个 rank 的 `heals=[]`。B 每个 rank 的基线 `heals=[0]`，故障阶段 `heals=[1,2,5]`。其中 0 和 1 是启动同步。跨组配对为 A 的 rank i 到 B 的 rank i，不能只修 B rank 0。
- [ ] 同一次运行内每个目标步的 `commit_id` 在所有 rank 一致。两次运行独立签证，按同一逻辑 rank 比较输入、模型、优化器、调度器、RNG、游标、有效 token、loss、grad_norm 和计数。另比两组同坐标持久分片。核对 `tb/*/replica_*/` 的事件及 `checkpoint/step-{1,6}` 和 `checkpoint/ft-replicat-*/step-*` 内的元数据与分片。
- [ ] 双副本四次恢复的 `(quorum, restored_step, next_commit)` 为 `(2,1,2) (3,2,3) (4,4,5) (5,5,6)`。单副本为 `(2,1,2) (3,4,5)`。这里的 `next_commit` 指确认恢复版本后首次提交的版本。
- [ ] 每个故障点都核对 `launch.json`、`replica-*.log` 和 `logs-*/`，记录每组的拒票、查证、停卡、发布、重配和等待时长。区分训练线程等待和设备重启。重建后检查旧 Work 不再写入，新通信组的探针成功。

已有证据可从训练仓根目录重新运行同一验证器。它会重新生成 `recovery_times.json`，原始 JSON、DCP 和事件文件须保留。故障阶段的第 1 步使用指向基线的绝对符号链接，迁移目录后先检查这些链接是否仍指向同一次实验的基线。

```bash
python - "$OUT/tp2_ep4" <<'PY'
import json
import sys
from pathlib import Path
from tests.integration_tests.step_recovery import verify

root = Path(sys.argv[1])
verify(root, "tp2_ep4", 6)
for path in sorted((root / "fault").glob("replica-*-rank-*.json")):
    trace = json.loads(path.read_text())
    counts = [len(trace["steps"][str(s)]["attempts"]) for s in range(2, 7)]
    print(path.name, "heals", trace["heals"], "attempts", counts)
PY
```

### 对照恢复日志

在故障副本的 `L0 plan=` 日志中核对 `action` 与 `state`。K 表示本轮开始时已提交的步数。故障标签只描述注入位置，实际决策以原轮证书和副本内所有 rank 的汇聚结果为准。

| 条件 | action | state | 本次注入示例 |
| --- | --- | --- | --- |
| 未授权，原状态可信 | `RETRY_SAME_STEP` | `KEEP_STATE` | 第 2 步 |
| 未授权，持久状态被污染 | `RETRY_SAME_STEP` | `RESTORE_S_K` | 第 3 步 |
| 已授权，全组输入封存、更新完成标记一致、状态干净且无需设备修复 | `FINISH_LOCAL` | `KEEP_STATE` | 第 4 步，已完成更新的 rank 不再写入 |
| 已授权，有污染、需要设备修复或无法全组本地补完 | `CONTINUE_NEXT_STEP` | `RESTORE_S_K1` | 第 5 步，须有匹配原证的已发布源和本地输入终点 |

回复超时先查原轮。只有表决已关闭且明确未授权才能按前两行处理。结果未知、所需版本无源或恢复条件不满足时退出 L0，不能用旧磁盘状态撤销已授权更新。

### 健康副本在哪一步等

同步协议固定成员，所有副本共同授权。授权前收到拒票，A 结束旧轮，保留 `S_K`，必要时向 B 供源，两组各自回到本地输入起点。授权后 A 可以完成已获授权的更新，发布 `S_(K+1)`。A 在 `prepare_next_step()` 会合，直到所需恢复与全员 `RECOVERED` 确认结束。末步也要服务这次会合。A 不会独自执行下一训练步或覆盖供源分片。

第 6 节显式切换到 `elastic` 后，健康组可在修复期间连续提交。供源会在归队边界暂停更新，保持 D2D 读取的原位分片稳定。

训练暂停不必然触发 `stop_device`。配套后端接到未授权的中断通知时会停止发起旧轮通信，等待本地退出信号最多 200 毫秒。若已退出，通常只需重建跨副本通信组。若仍阻塞，A 的 rank 也可能停卡。是否需要设备恢复在每个副本内部汇聚，不能据此认定对端所有设备均坏。纯 HCCL 原地重启默认关闭，停卡后未满足重启条件则退出。

## 4. 单独安排的故障实验

以下用例需要平台故障注入或独立测试入口。第 2 节的探针不会制造真实 HCCL hang 或 UCE。用相同的 `tp2_ep4` 拓扑和独立目录，每次只注入一种故障，保留相同起点的无故障对照。预期退出用例须核实退出原因和最后一致版本，进程非零退出本身不能作为通过依据。

### 4.1 通信与回滚边界

| 勾选 | 单次实验 | 通过条件 |
| --- | --- | --- |
| ☐ | B 授权前失败，分别在 A 已封存输入、A 尚在通信时注入 | 前者 A 无需停卡。后者记录实际打断方式和各 rank 退出时间。任一情形都不能在无证书时写优化器 |
| ☐ | 只在 B 一个 rank 的取数、EP 交换、前向、反向或 FSDP 梯度 hook 处中断，其余 rank 正常执行 | 逐项核对同组唤醒、各 FSDP 根与专家瞬态复位、重放前缀，以及下一次提交的模型、优化器、调度器、RNG、游标、token 和批次计数。卡在集合通信时另按下一行判定 |
| ☐ | 上一已提交步异步保存，延迟 staging 或令其失败 | 等待读取结束后才能开始新尝试。staging 失败应退出，不重做新步，不把不完整目录当作恢复起点 |
| ☐ | 拒票后同一目标步下一次尝试获授权，在记录保留期内用被拒轮原键查证 | 旧键仍返回原拒票，只有新键可查回新证书。记录 run_id、incarnation_id、base_step、attempt_epoch、quorum_id 和 commit_id |
| ☐ | 分别在 FSDP all-gather、reduce-scatter、跨副本梯度规约、EP dispatch 或 combine 阻塞 | 检测到阻塞，旧轮停止写入。重启未准入时退出。已准入时查 stop、restart、resume、双边新代次和组内探针，验证下一步结果 |
| ☐ | B 在授权后中断，延迟 B 恢复但保持在预算内 | A 只完成本轮，供源期间分片不变。B 完成回读和全员确认后才能继续，A 无提前的下一步输入或更新 |
| ☐ | B 丢授权回复，按原证本地补完。先只扣住 A 的最后一份 `RECOVERED`，再独立重跑只扣住 B 的最后一份 | 两侧即使都已发布，任一 ACK 缺失时均不得从 `train_step` 返回、保存或开下一步。预算内解除后每 rank 只更新一次。区分 A 的本地指标回调和最终放行 |
| ☐ | 丢回复且原轮查证未知，或两组均脏、单副本脏、分片坐标错误、传输中断 | 分开验证。无依据时不重投、不猜测回滚、不发布损坏状态，不把失败的接收方用作源 |
| ☐ | B 授权前变脏。将 `TORCHFT_RECV_CHUNK_BYTES` 设为 1048576，确认载荷至少三块，在第一块已写入、第三块已投递时令第二块写回失败 | 记录已投递请求、各次等待剩余时间、首错和 HBM 峰值。只在原传输与 ACK 预算内收尾，无新投递、后续写回或第二份超时。B 失败 rank 不发 `RECOVERED`，全员退出，不得重用部分写入状态。另测投递中断及等待失败 |
| ☐ | 恢复阶段再次报错、预算耗尽，或默认策略下连续第 4 次失败 | 退出 L0，保留首错和最后完整 DCP。确认外围接管，记录是否需要整作业重启 |

纯通信实验先验证 HBM 可信、旧写已停止，再在独立训练配方启用 `allow_hccl_restart`。该选项不会启用 UCE。自动验证器不接受额外的训练配置开关。

### 4.2 UCE 原地恢复

- [ ] 固定硬件和软件版本。先在这台机器上用单卡确认进程、异常和内存事件可观测，再用双卡确认通信恢复。单卡和双卡结果单列。8 卡正式用例在 B 的一个指定 rank 注入，记录设备 ID、PID、事件标识、受损地址范围和复发次数。
- [ ] 使用平台支持的注入与回执渠道。保留默认 NPUCachingAllocator。使用现场版本对应的 `UcePolicy`，在首次会合前绑定 `trainer.ft_manager.backend.bind_qualified_uce(policy)`，记录复发窗口、次数上限、样本量和最低修复率。当前包未提供现场回执服务。未绑定或无法核验时，按退出路径验收。
- [ ] 独立核对 `classify_memory`、`repair_confirmed` 和 `refresh_and_verify_remaining`。同一次事件的底层修复回执、已接收 storage 的字节全覆盖、unsafe 状态和 checkpoint 之外的存活分配都需有证据。返回码和 `restart_device` 正常返回均不足以单独证明修复成功。

| 勾选 | 8 卡受控场景 | 验收条件 |
| --- | --- | --- |
| ☐ | Tier 0，确认未污染计算状态且尚未授权 | 本地输入重放，无额外权重恢复。检查实际设备动作 |
| ☐ | Tier 1，授权前污染持久参数 | 训练进程 PID 保持，故障卡重建资源且保留 unsafe 检查。B 全组从 A 取 S_K，重放一次并对比下一步 |
| ☐ | Tier 1，授权后部分更新 | PID 保持，确认原证、A 已发布 S_(K+1)、B 全组前滚和后续多步一致。无重复更新 |
| ☐ | Tier 2、复发超限、修复未证实、遗漏存活分配、残留 unsafe 或通信未恢复 | 各自单测，失败组不给成功确认，不供源，交给外部重启。进程死亡单列。无信号静默错误需独立 SDC 检测 |

对于 Tier 1，核对 `restart_device(rebuild_all_resources=True, disable_tensor_unsafe_check=False)`、同事件修复成功、`resume_hccl_comm` 和新通信组探针。组内仅受通信波及的其他卡还需要纯通信重启资格。统计原地成功率时，以注入前确定的 Tier 1 候选数为分母，分子只计原 PID 存活、到达 T5 且状态一致的次数。超时、退出和一致性失败均计入分母。

## 5. 记录时延和交付证据

- [ ] 单机使用同一单调时钟。按事件关联 T0 故障、T1 检测、T2 故障组退出旧轮、T3 设备就绪、quorum 会合、PG ready、T4 全体恢复确认和 T5 恢复版本之后首次有效提交。真实阻塞用外部事件时间作 T0，记录最慢 rank 及健康侧等待。
- [ ] 同步探针的逐 rank `recoveries` 记录 `enter_ns`、`pg_start_ns`、`pg_ready_ns` 和 `ack_ns`。参与本地故障处置的 rank 另有 `t1_ns` 至 `t3_ns`。故障组取最早 T1、最晚 T2 和最晚 T3，逐段核对 `detect_ms`、`abort_ms` 和 `device_ms`。无需设备动作时 T3 取 T2，有设备动作时以进入会合近似 T3。健康供源组可以先进入等待。
- [ ] `recovery_times.json` 中 `wall_ms` 从最早注入到最晚恢复确认，`resume_ms` 到最晚返回的下一次提交。探针含额外回读开销。在健康侧剩余计算不超过故障侧耗时的适用域内，复核 `T4 − T0 ≤ 30 秒`、`T5 − T0 ≤ 30 秒 + 正常单步时间`。验证器只检查事件和顺序，时延目标须另判。
- [ ] `client_fault_side_ms`、`client_peer_tail_ms` 和 `client_net_estimate_ms` 是单机客户端估计。另从 `run.log` 取同一 Lighthouse 实例的 `L0 rendezvous`，排除引导轮，按 run、incarnation、epoch、quorum、step 分组。核对各 group 的 `server_arrival_ns`，健康组和故障组分别取最大值 H 与 F。健康侧额外等待为 `max(0, H − F) / 1e6` 毫秒，无其他组时取 0。wall 减此差得到诊断用 net。服务端相对时钟不能与客户端 T0 直接相减。缺记录须标明，不得默认健康侧先到。
- [ ] 第 4 步的 `resume_ms` 可能包含第 5 步的另一次恢复。独立性能测试每次只注入一个故障，按失败、超时、成功分别统计。
- [ ] 无探针稳态测量使用相同拓扑、模型和数据，记录预热后样本数、单步 p50/p95/max、授权耗时占比、各 rank D2D 字节、耗时和 HBM 峰值。授权增量目标小于 1%。跨副本汇总专家计数改变训练数值基线，另用代表性数据对比原配方与 L0 的收敛。
- [ ] 保存整个 `OUT` 目录，保留符号链接。附上各卡硬件事件和 CANN/HCCL 日志。对每次注入填一行，未执行的硬件实验填“未测”。

| 实验 / profile | 版本与证据目录 | 故障组 / rank / PID 前后 | 注入点 / 证书 | A 等待与停卡 | B 恢复版本 / 传输字节 | T4−T0 / T5−T0 | 状态比对 / 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |

## 6. 验证弹性缩容和自动 D2D 归队

沿用第 1 节的 Bash 会话、设备分配和空闲端口。确认当前 Python、原生扩展和训练仓都有弹性入口。第 2 节的默认命令及其判断标准保持独立。

```bash
cd "$TITAN_SRC"
git merge-base --is-ancestor add5f156d82be25e3e57b5d5b20ebe5f644f5c64 HEAD
test -f tests/integration_tests/step_recovery_elastic.py
test -f "$TORCHFT_SRC/src/recovery/elastic.rs"
python - <<'PY'
from torchft import _torchft
from torchft.recovery import ElasticStateAdapter
assert _torchft.ELASTIC_RECOVERY_PROTOCOL_VERSION == 1
print("elastic/1", _torchft.__file__, ElasticStateAdapter.__name__)
PY
run_910b_elastic_case() (
    set -euo pipefail
    local profile="$1" fault="$2"
    local folder="$OUT/elastic-$profile-$fault"
    mkdir "$folder"
    local cmd=(python -m tests.integration_tests.step_recovery
        --profile "$profile" --steps 6 --timeout 1700 --dump_folder "$folder"
        --recovery-mode elastic --elastic-fault "$fault")
    "${cmd[@]}" --dry-run |& tee "$folder/dry-run.log"
    "${cmd[@]}" --check-runtime |& tee "$folder/preflight.log"
    "${cmd[@]}" |& tee "$folder/run.log"
    grep -F "L0 elastic PASS $profile $fault," "$folder/run.log"
    cat "$folder/elastic_recovery.json"
)
run_910b_elastic_case tp2_ep4 pre_dirty
run_910b_elastic_case tp2_ep4 post_dirty
```

| 勾选 | 第 2 步故障 | 提交与归队的判据 |
| --- | --- | --- |
| ☐ | `pre_dirty`，A 的 rank 0 在表决前污染参数 | 旧轮拒绝。B 压缩为逻辑副本 0，物理卡不变。B 单独重算完整第 2 步，继续提交第 3 步。随后 B 的每个 rank 向 A 对应 rank 供源 |
| ☐ | `post_dirty`，B 的 rank 0 已写优化器，尚未推进 LR | 保留双组已授权的第 2 步，A 发布该步，再单独完成第 3 步。随后 A 向 B 全组供源，B 不重复更新或补发缺席步骤的指标 |

- [ ] 两例各从同模式基线第 1 步的完整 DCP 与本地游标启动。探针等待健康组实际发布第 3 步后才允许故障组报 `READY`。从 `fault/replica-*-rank-*.json` 核对 `commits`、`ready_ns`、`heals`、`steps` 和 `published`，验收 `3 ≤ M = rejoined_step < 6`。未就绪就卡住或第 6 步才归队均无法证明恢复后共同训练。
- [ ] 核对进程组代次 1 → 2 → 3。健康组在缩容时保留自己的已发布版本，故障组从 1 直接进入第 3 代。同一次归队只接收一个步号 M。D2D 开始至 ACK 之间不得写下一步。M+1 起两组均参与，末步各对应 rank 的参数、优化器槽位和调度器一致。
- [ ] 固定 GBS 8。每组内 `dp_shard=2, TP=2, EP=4`，正常每组 2 个累积单元，缩容后健康组 4 个。按各步 `attempts` 核对真实参与计算的 `used`、样本顺序和有效 token 分母。故障组只在 CPU 上追赶数据，检查本地游标、样本滚动摘要、LR 与已见 token。
- [ ] 归队前第 2 到 M−1 步跳过所有 DCP。检查 `skipped_checkpoints` 和磁盘目录，从 M 步恢复各组游标存盘，末步具备完整状态。用同模式基线核对 TensorBoard、loss 和 grad_norm。脚本使用试验阈值 `math.isclose(rel_tol=1e-3, abs_tol=1e-5)`，同时记录 `max_absolute_error`。重复无故障运行以校准阈值，规约顺序与随机流消耗会影响跨运行数值。
- [ ] 记录健康组独立完成的步数、PG 重建、D2D 与游标追赶。报告中的 `ready_to_ack_ms` 包含就绪后等待提交边界的时间以及探针开销。另据 `L0 quorum`、`L0 PG ready` 和 `T4` 区分等待与实际传输。传输及 ACK 的预算为 10 秒，包含补读缺席数据。第 5 节同步恢复的总时限不直接用于整个离组期。
- [ ] 先跑通上述两例，再用相同函数依次替换 profile 为 `cp2_ep4`、`efsdp`、`hsdp` 和 `flash`。单副本没有 D2D 源。需单独验证平台设备事件时，沿用第 4 节准入，不把软件异常计作真实 UCE。

实际训练在两组都显式设置 `--fault-tolerance.recovery-mode=elastic --fault-tolerance.elastic-min-replicas=1`，并使用相同的正整数 `--training.steps`。Lighthouse 和 Manager 的启动人数仍是 2。故障组必须显式离组，单纯失去心跳不会放行。把下限改成 2 时，剩余的一组会等待伙伴归队。末步总要等齐。无可信发布者、失去进程、缺失证书或超时应退出，交外部系统重启。

### 复查入口

- TorchFT 的[训练回调](runner.py)、[分诊和会合](manager_ex.py)、[控制面投票与恢复确认](../../src/recovery.rs)、[弹性成员管理](../../src/recovery/elastic.rs)、[分片传输](transport.py)和[恢复预算](budget.py)。
- 配套训练仓的 `tests/integration_tests/step_recovery.py`、`tests/integration_tests/step_recovery_probe.py`、`torchtitan_npu/extensions/torchft/backend/{hccl,uce}.py` 和 `docs/feature_guides/torchft_step_recovery.md`。
- 固定版本的 [TorchNPU UCE 检查和修复分支](https://github.com/Ascend/pytorch/blob/54e365d3e3614299bccd17f06916544c3880c9fc/torch_npu/csrc/npu/Module.cpp#L726-L835)及[设备重启参数](https://github.com/Ascend/pytorch/blob/54e365d3e3614299bccd17f06916544c3880c9fc/torch_npu/npu/_recovery.py#L59-L85)。
