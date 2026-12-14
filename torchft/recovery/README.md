# 同步 Step 恢复协议 v1

2026-12-14，Codex。

`torchft.recovery` 是可选入口，适用于进程仍存活、成员固定、各组分片相同的同步副本。副本数可取任意正整数。Lighthouse 的 `min_replicas` 和各 Manager 的 `min_replica_size` 都取本次作业的副本总数。单副本没有外部恢复源。普通 `torchft.Manager` 仍沿用原流程。请从同一份源码构建 Python wheel、PyO3 扩展和 Lighthouse，参见[源码安装](../../README.md#installing-from-source)。每次独立启动使用新的 run ID 或 incarnation ID。Lighthouse 只保存本次进程内的证书，丢失控制面时需要整组重启。

在单机 8 卡上验证训练端时，按[Ascend 910B 实验清单](ascend_910b_8p_checklist.md)运行六种拓扑。清单列出逐步回滚与前滚判据、健康副本的等待位置，以及需要单独注入的 HCCL 和 UCE 场景。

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

[Runner](runner.py) 每次尝试只投一次票。授权前干净失败重放本地数据，脏失败先恢复已提交的 K。丢失回复先查原轮证书，授权后只有封存输入和本地进度都可信时才能本地补完。部分写入从健康组接收已发布的 K+1。无源、判定未知、恢复超时、恢复期间再次出错或超过连续重试上限均退出。

[传输层](transport.py) 复用 PGTransport 的分块收包。写入前核对会话、步号、证书、源 rank、代次、分片和别名布局。接收后校验内容，再恢复优化器引用、各组自己的数据位置与 RNG。所有参与者确认后才重新放行。要求目标 storage 可映射，拒绝不兼容的视图与布局。设备上的块校验用于发现传输差错，完整逐值比较仍需单独执行。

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

[多 rank 用例](runner_test.py)使用真实 Rust 服务和 Gloo，覆盖同步重放、本地补完、跨组前滚、长步监听与终止路径。各框架还需在实际硬件上验证设备打断、重配、分片数值和耗时。
