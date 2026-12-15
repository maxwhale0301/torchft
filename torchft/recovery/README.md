# Step 恢复协议 v1 与可选弹性恢复

2026-12-15，Codex。

`torchft.recovery` 是可选入口，适用于进程仍存活、各组分片相同的同步副本。默认 `synchronous` 固定全体成员。显式选择 `elastic` 后，故障组修复期间允许缩小参与集合。初始副本数可取任意正整数。Lighthouse 的 `min_replicas` 和各 Manager 的 `min_replica_size` 都取初始副本总数。单副本没有外部恢复源。普通 `torchft.Manager` 仍沿用原流程。请从同一份源码构建 Python wheel、PyO3 扩展和 Lighthouse，参见[源码安装](../../README.md#installing-from-source)。每次独立启动使用新的 run ID 或 incarnation ID。Lighthouse 只保存本次进程内的证书，丢失控制面时需要整组重启。

在单机 8 卡上验证训练端时，先读 [Ascend 910B 实验手册与参考脚本](ascend_910b_validation.md)。手册覆盖同步与弹性训练、HCCL 打断和重建、原位 D2D、真实 UCE、计时、磁盘续训和长跑。逐步回滚与前滚判据可查阅[8 卡实验清单](ascend_910b_8p_checklist.md)。

## 接入

每个 rank 提供[状态适配器与通信后端](protocols.py)。启动时会校验协议版本及方法签名。框架负责实现本地设备和状态操作，TorchFT 负责表决、分诊、选源与下一轮会合。下面的函数假设分布式环境变量和 Lighthouse 已配置，`backend` 与 `pg` 使用同一跨组进程组，`make_adapter` 绑定训练器及其稳定的数据迭代器。

```python
from torchft.recovery import ManagerEx, StepRecoveryRunner


def connect(pg, backend, device, run_id, incarnation_id, replica_index, replicas, make_adapter):
    manager = ManagerEx(
        pg,
        backend=backend,
        device=device,
        run_id=run_id,
        incarnation_id=incarnation_id,
        replica_index=replica_index,
        min_replica_size=replicas,
    )
    return manager, StepRecoveryRunner(manager, make_adapter(manager))


def train_one(manager, runner, compute_and_seal, apply_update, publish_metrics):
    outcome = runner.run_step(
        manager.current_step(), compute_and_seal, apply_update, publish_metrics
    )
    manager.prepare_next_step()
    return outcome
```

- 每个副本的 `replica_index` 从 0 开始。所有组的本地 rank 数及其状态布局必须一致。加载磁盘状态要在首次 `run_step` 前完成。首轮默认由副本 0 同步初始分片。
- 第一个回调负责前反向、完成通信、梯度处理和封存候选状态。只允许写瞬态值。如果授权前已污染持久状态，抛出 `DirtyStateError`。后端应将设备故障与普通 Python 异常分开归类。
- 第二个回调只在获得原轮授权后执行。它是优化器、持久偏置和调度器的唯一写者。不能重新表决或发起需要未授权同伴参加的新 collective。部分更新按脏状态处理。
- 第三个回调在提交后接收绝对步号，仅用于指标。即使失败也不会重做更新。每个 rank 在存盘或退出前都要调用 `prepare_next_step()`，末步仍须为故障组提供已提交状态。写盘只允许使用 `published_step`。关闭时调用 `manager.shutdown()` 并释放后端资源。
- 若抛出 `RestartRequiredError`，立即退出训练路径。不得自行重新调用本步、复用已失效进程组，或把部分接收的目标作为供源。

## 决议与传输

`ManagerEx` 校验后端和适配器的版本与方法签名。Runner 在开步前一次校验 `step_fn()`、`optimizer_step_fn()`、`on_commit(committed_step)`。三者必须能够按相应的位置参数同步调用。协程和生成器不能作为这些回调。

[Runner](runner.py) 每次尝试只投一次票。授权前干净失败重放本地数据，脏失败先恢复已提交的 K。丢失回复先查原轮证书，授权后只有封存输入和本地进度都可信时才能本地补完。部分写入从健康组接收已发布的 K+1。无源、判定未知、恢复超时、恢复期间再次出错或超过连续重试上限均退出。

[原轮查证](../../src/recovery.rs)按完整 `StepIdentity` 校验作业、重启代次、基步、尝试代次、quorum 和提交 ID。即使同一目标步已在下一轮成功，旧轮查询仍只能读到自己的原裁决。缺失证据返回未决。仅替换 Python 文件无法更新 Rust 的查询逻辑。

`L0 T1` 记录错误类型和首错时间，`L0 T2` 记录组内退出及聚合结果。保留 Lighthouse 的 info 日志。`L0 rendezvous` 的 `server_arrival_ns` 记录各组请求进入同一服务的相对时刻，在会合返回时打印。可按作业、代次和步号比较两侧到达时间，不能跨服务实例相减或直接与客户端时钟相减。见[单机计时口径](ascend_910b_8p_checklist.md#5-记录时延和交付证据)。

[传输层](transport.py) 复用 PGTransport 的分块收包。写入前核对会话、步号、证书、源 rank、代次、分片和别名布局。接收后校验内容，再恢复优化器引用、各组自己的数据位置与 RNG。所有参与者确认后才重新放行。要求目标 storage 可映射，拒绝不兼容的视图与布局。设备上的块校验用于发现传输差错，完整逐值比较仍需单独执行。

L0 把阶段剩余时间传给 [PGTransport](../checkpointing/pg_transport.py)。发送或分块接收在投递、等待、写回时出错，仍持有当前缓冲区，只对已经投递、尚未等待的请求按原截止时间尝试收尾，包括预取块。剩余时间不足 1 毫秒时停止等待。收尾保留首错，不能继续写回，也不能证明设备已经排空。失败方不发 `RECOVERED`，整轮退出。普通通道未传 `remaining_timeout` 时沿用原等待行为。

下游已覆盖的 `_drain_chunk(works, ...)` 仍只收到当前块的 `list[Work]`，可用 `works=` 转发给父类。预取请求由外层持有，不要求旧适配器识别下一块的请求。

## 允许健康组继续训练

在上例的每个 `ManagerEx` 上增加 `recovery_mode="elastic", elastic_min_replicas=1, final_step=100`。将 100 换为作业最后一个提交的绝对步号。最少参与组数取 1 到初始副本数之间的整数，默认 1。各组仍需全员启动，使用相同的模式、下限和末步。弹性模式要求原生扩展的 `ELASTIC_RECOVERY_PROTOCOL_VERSION == 1` 和配套 Lighthouse。默认模式沿用原握手和适配器接口。混用模式或成员配置不一致会拒绝启动。

1. 授权前的干净失败和授权回复丢失仍先走原决议路径。多个组参与时，需要替换状态或恢复设备的故障组显式报告 `REPAIRING` 并等待离组确认。Lighthouse 收齐原轮成员报告、确认决议和干净发布者后，按下限放行剩余组。单纯缺失心跳不会移除投票者。
2. 票前拒绝时，活跃组从 K 重算完整下一批。票后部分更新时，活跃组保留已提交的 K+1。满足下限且尚有训练步时，本轮新离开的组即使很快就绪也会让健康组先计算。若低于下限则等待足够的组返回。
3. 修复组以同一成员身份报 `READY`。Lighthouse 在提交边界把就绪组加入下一份成员表，绑定当时已发布的状态 M 和原证书。Manager 根据原签署组中可用的发布者分配 D2D。新进程组按现有成员重建，供源持有活跃参数直到分片传输、恢复及全员 ACK 完成。随后从 M+1 一起训练。最终提交必须等所有初始组就绪，才可保存和退出。

框架还需实现以下约定。

- 状态适配器实现 [ElasticStateAdapter](protocols.py) 的 `restore_elastic_state(state)`。它接收经传输层校验的目标状态，必须按绝对步号恢复模型、优化器、调度器及计数，并推进本地数据位置。同步启动和原步恢复仍使用 `restore_committed_state`。不得复制供源的本地游标或 RNG。
- 每次计算按 `manager.num_participants()` 和 `manager.participating_rank()` 分配完整全局批量，逻辑序号可变，物理身份保持不变。各活跃组的工作量可能不相等。应按全局有效 token 数归一化，在本地累积完成后统一规约梯度，避免逐微批跨组同步。`batches_committed` 以初始组数计数，表示已提交的逻辑进度。
- 训练循环使用 `outcome.committed_step` 更新绝对步号。跨步归队不会重放缺席期间的更新和指标。每次返回后调用 `prepare_next_step()`，包括末步。涉及所有组游标的存盘必须等全员参与。不得持有旧成员表跨步发起 collective。
- 设备修复、就绪等待、通信重建和传输确认分别计时。就绪请求受 `quorum_timeout` 限制，恢复传输和 ACK 的 10 秒预算包含框架本地追赶。若无源、状态不符、等待超时或进程退出，交由外部重启。恢复期间没有新进程注册或换机调度。

[Lighthouse 成员协商](../../src/recovery/elastic.rs)、[Manager 选源](../../src/manager.rs)和 [Python 重配与恢复](manager_ex.py)共同完成自动归队。8 卡实验及数值判据见[单机清单](ascend_910b_8p_checklist.md)。

## 本地验证

在仓库根目录运行 Rust 测试。下面的 Python 命令在安装本仓 wheel 和 pytest 相关测试依赖后执行。从源码验证时须先按 README 构建与解释器匹配的开发扩展。需要本机回环通信。

```bash
cargo test --lib
(
    cd /tmp || exit 1
    package=$(python -c 'import pathlib, torchft; print(pathlib.Path(torchft.__file__).parent)')
    python -m pytest -q "$package/recovery" "$package/optim_test.py" "$package/futures_test.py" "$package/checkpointing/pg_transport_test.py"
)
```

[多 rank 用例](runner_test.py)使用真实 Rust 服务和 Gloo，覆盖同步重放、本地补完、跨组前滚、长步监听、离组后连续提交、动态归队、下限、末步与终止路径。各框架还需在实际硬件上验证设备打断、重配、分片数值和耗时。
