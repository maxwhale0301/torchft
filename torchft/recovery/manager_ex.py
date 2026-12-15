# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""按当前成员同步授权的 L0 Manager。普通 Manager 不加载本模块。"""

from __future__ import annotations

import logging
from concurrent.futures import Future
from datetime import timedelta
from time import monotonic, monotonic_ns
from typing import Any, cast, Literal

import torch
from torchft import _torchft as native
from torchft.manager import Manager
from torchft.process_group import ProcessGroup

from .budget import RecoveryBudget
from .exceptions import (
    DirtyStateError,
    RestartRequiredError,
    TorchFTCommitTimeoutError,
    VoteRejected,
)
from .protocols import (
    AttemptContext,
    check_protocol,
    ElasticStateAdapter,
    Failure,
    FailureKind,
    PROTOCOL_VERSION,
    RecoveryPlan,
    RecoveryStateAdapter,
    SnapshotMetadata,
    TransportRecoveryBackend,
)
from .transport import RecoveryTransport


logger = logging.getLogger(__name__)


def _replica_name(index: int, count: int) -> str:
    # Lighthouse 和 Manager 均按字符串排序。跨过十组时仍须与数据及设备 rank 一致。
    return f"step_{index:0{len(str(count - 1))}d}"


class ManagerEx(Manager):
    """一次作业代次绑定一个 Lighthouse。框架在加载磁盘状态后才冻结基线。"""

    auto_begin_step = False

    def __init__(
        self,
        pg: ProcessGroup,
        *,
        backend: TransportRecoveryBackend,
        device: torch.device,
        run_id: str,
        incarnation_id: int,
        replica_index: int,
        min_replica_size: int = 2,
        max_consecutive: int = 3,
        init_sync: bool = True,
        recovery_mode: Literal["synchronous", "elastic"] = "synchronous",
        elastic_min_replicas: int = 1,
        final_step: int | None = None,
        **kwargs: Any,
    ) -> None:
        if getattr(native, "RECOVERY_PROTOCOL_VERSION", None) != PROTOCOL_VERSION:
            raise RuntimeError("L0 requires the matching torchft native extension")
        check_protocol(backend, TransportRecoveryBackend)
        if not run_id.strip() or incarnation_id < 0 or not 0 <= max_consecutive <= 3:
            raise ValueError("invalid run_id, incarnation_id or retry limit")
        if not 0 <= replica_index < min_replica_size:
            raise ValueError("L0 replica index must belong to the initial job")
        if recovery_mode not in ("synchronous", "elastic"):
            raise ValueError("unknown L0 recovery mode")
        self.recovery_mode = recovery_mode
        self._elastic: tuple[int, int] | None = None
        if recovery_mode == "elastic":
            if getattr(native, "ELASTIC_RECOVERY_PROTOCOL_VERSION", None) != 1:
                raise RuntimeError(
                    "elastic recovery requires matching torchft native support"
                )
            if (
                not 1 <= elastic_min_replicas <= min_replica_size
                or final_step is None
                or final_step < 1
            ):
                raise ValueError("invalid elastic replica floor or final step")
            self._elastic = (elastic_min_replicas, final_step)
        self._job_members: list[str] = []
        self.backend = backend
        self.run_id = run_id
        self.incarnation_id = incarnation_id
        self.replica_index = replica_index
        self.max_consecutive = max_consecutive
        self.consecutive_failures = 0
        self._transport = RecoveryTransport(pg, device)
        self._members: list[str] = []
        self._prepared_quorum_step: int | None = None
        self._attempt_id = 0
        self._epoch = 0
        self._key: native.StepIdentity
        self._certificate: native.CommitCertificate | None = None
        self._decision: bool | None = None
        self._watch: Future | None = None
        self._notified: float | None = None
        self._awaiting_resume: tuple[int, float] | None = None
        self._exited_at: float = 0
        self._published = False
        self._terminal = False
        self._last_plan: RecoveryPlan | None = None
        self._budget: RecoveryBudget | None = None
        self._baseline_id = ""
        self.committed_id = ""
        self.context: AttemptContext
        self.adapter: RecoveryStateAdapter
        super().__init__(
            pg,
            load_state_dict=None,
            state_dict=None,
            use_async_quorum=False,
            min_replica_size=min_replica_size,
            init_sync=init_sync,
            replica_id=_replica_name(replica_index, min_replica_size),
            checkpoint_transport=self._transport,
            **kwargs,
        )

    def bind(self, adapter: RecoveryStateAdapter) -> None:
        check_protocol(adapter, RecoveryStateAdapter)
        if self._elastic:
            check_protocol(adapter, ElasticStateAdapter)
        if hasattr(self, "adapter"):
            raise ValueError("a recovery adapter is already bound")
        self.adapter = adapter

    def register_state_dict_fn(self, key, load_state_dict, state_dict) -> None:
        raise ValueError("L0 state is owned by its recovery adapter")

    def set_state_dict_fns(self, load_state_dict, state_dict) -> None:
        # 旧版上层在构造磁盘 checkpointer 时无条件安装四项回调。
        logger.debug("L0 adapter owns live recovery, skipping legacy state callbacks")

    def start_quorum(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("L0 quorum must be opened by hold_before_step")

    @property
    def published_step(self) -> int | None:
        return self._step if self._published and not self._terminal else None

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        if self._baseline_id or self._terminal:
            raise RestartRequiredError(
                "disk state can only be loaded before the first rendezvous"
            )
        if (
            state_dict["step"] < 0
            or state_dict["batches_committed"]
            != state_dict["step"] * self._min_replica_size
        ):
            raise ValueError("checkpoint progress does not match L0 membership")
        super().load_state_dict(state_dict)

    def _freeze(self) -> None:
        bundle = self.adapter.freeze_committed_state_bundle(self._step)
        if (
            bundle.committed_step != self._step
            or bundle.commit_id != self.committed_id
            or bundle.committed_unit_index != self._step
            or bundle.committed_batches != self._batches_committed
        ):
            raise RestartRequiredError("adapter published a conflicting step receipt")

    def hold_before_step(self, step: int) -> None:
        if self._terminal or step != self._step:
            raise RestartRequiredError("invalid L0 step or terminal manager")
        if not self._baseline_id:
            self._baseline_id = f"baseline:{self.run_id}:{self.incarnation_id}:{step}:{self._batches_committed}"
            self.committed_id = self._baseline_id
            self._freeze()
            self._published = True
        if self._prepared_quorum_step is not None:
            prepared, self._prepared_quorum_step = self._prepared_quorum_step, None
            if (
                prepared != step
                or self.errored() is not None
                or self.backend.errored() is not None
                or not self.backend.is_device_healthy()
                or not self._published
            ):
                raise RestartRequiredError(
                    "prepared recovery quorum is no longer valid"
                )
            return
        self._rendezvous(None)

    def prepare_next_step(self) -> None:
        """在写盘或退出前服务另一组的前滚请求。下一次开步只消费一次本次会合。"""
        if self.published_step is None or not self._baseline_id:
            raise RestartRequiredError("cannot rendezvous before publication")
        if self._prepared_quorum_step is None:
            try:
                self.hold_before_step(self._step)
            except Exception as error:
                self.terminate()
                raise RestartRequiredError(
                    f"post-publication rendezvous failed: {error}"
                ) from error
            self._prepared_quorum_step = self._step

    def _validate_certificate(
        self,
        cert: native.CommitCertificate,
        step: int,
        commit_id: str,
        *,
        current: bool,
    ) -> None:
        if (
            cert.producer != "lighthouse"
            or not cert.valid_checksum()
            or cert.run_id != self.run_id
            or cert.incarnation_id != self.incarnation_id
            or (cert.base_step, cert.target_step) != (step - 1, step)
            or cert.commit_id != commit_id
            or cert.certificate_id != f"lighthouse/{commit_id}"
            or not self._valid_members(cert.member_set, fixed=current)
            or (
                current
                and (cert.attempt_epoch, cert.quorum_id)
                != (self._epoch, self._quorum_id)
            )
        ):
            raise RestartRequiredError("stale or invalid commit certificate")

    def _valid_members(self, members: list[str], *, fixed: bool) -> bool:
        if fixed or not self._elastic:
            return members == self._members
        # 历史证书保留原签发组，允许与当前组不同，禁止陌生进程或重复成员。
        return (
            self._elastic[0] <= len(members) <= self._min_replica_size
            and members == sorted(set(members))
            and set(members).issubset(self._job_members)
        )

    def _check_membership(self, q: native.QuorumResult) -> None:
        size = len(q.replica_ids)
        if not self._job_members:
            if [s.split(":")[0] for s in q.replica_ids] != [
                _replica_name(i, self._min_replica_size)
                for i in range(self._min_replica_size)
            ]:
                raise RestartRequiredError("inconsistent initial L0 membership")
            self._job_members = list(q.replica_ids)
        elif not self._valid_members(q.replica_ids, fixed=False):
            raise RestartRequiredError("inconsistent L0 membership")
        if (
            size != q.replica_world_size
            or not 0 <= q.replica_rank < size
            or q.replica_ids[q.replica_rank] != self._job_members[self.replica_index]
            or len(q.reconfigure_handles) != size
            or len(set(q.reconfigure_handles)) != size
            or any(not handle for handle in q.reconfigure_handles)
            or (
                q.replica_ids != self._members
                and self._members
                and not q.recovery_required
            )
            or (
                self._elastic
                and q.max_step == self._elastic[1]
                and size != self._min_replica_size
            )
        ):
            raise RestartRequiredError("inconsistent L0 membership or handles")

    def _request_quorum(
        self,
        step: int,
        state_id: str,
        *,
        dirty: bool,
        rejoining: bool,
        phase: str = "ACTIVE",
    ) -> native.QuorumResult:
        # 同步模式不向旧版原生扩展传入新参数。
        options: dict[str, Any] = {}
        if self._elastic:
            options["elastic"] = (*self._elastic, phase)
        budget = self._budget if phase != "READY" else None
        return self._client.recovery_quorum(
            self._group_rank,
            step,
            self._pg.get_reconfigure_handle(),
            budget.timeout() if budget else self._quorum_timeout,
            run_id=self.run_id,
            incarnation_id=self.incarnation_id,
            previous_epoch=self._epoch,
            commit_id=state_id,
            replicas=self._min_replica_size,
            dirty=dirty,
            source_ready=not dirty,
            rejoining=rejoining,
            elapsed_ms=budget.elapsed_ms if budget else 0,
            **options,
        )

    def _rendezvous(
        self, plan: RecoveryPlan | None, position=None, *, returning: bool = False
    ) -> None:
        step = plan.state_step if plan else self._step
        state_id = plan.commit_id if plan else self.committed_id
        bootstrap = self._epoch == 0
        dirty = returning or (
            plan.dirty
            if plan
            else (bootstrap and self._init_sync and self.replica_index != 0)
        )
        if not dirty and (not self._published or self.committed_id != state_id):
            raise RestartRequiredError(
                "cannot advertise an unpublished recovery source"
            )
        budget = self._budget
        if plan:
            logger.info(
                "L0 rejoin plan=%s monotonic_ns=%d", plan.plan_id, monotonic_ns()
            )
        q = self._request_quorum(
            step,
            state_id,
            dirty=dirty,
            rejoining=plan is not None,
            phase="READY" if returning else "ACTIVE",
        )
        if returning:
            if not self._elastic or not step <= q.max_step <= self._elastic[1]:
                raise RestartRequiredError("invalid elastic recovery target")
            if q.max_step > step:
                if q.commit_certificate is None:
                    raise RestartRequiredError(
                        "missing certificate for elastic advance"
                    )
                step, state_id = q.max_step, q.commit_certificate.commit_id
                position = None
            # 离组期间不占用健康组传输预算。收到新成员表后再为重配和 D2D 计时。
            budget = RecoveryBudget()
        self._check_membership(q)
        key = q.attempt
        if (
            key is None
            or key.run_id != self.run_id
            or key.incarnation_id != self.incarnation_id
            or key.base_step != step
            or key.attempt_epoch <= self._epoch
            or (not returning and key.attempt_epoch != self._epoch + 1)
            or key.quorum_id != q.quorum_id
            or q.max_step != step
            or dirty != q.heal
            or (plan and not q.recovery_required)
            or (
                q.heal
                and (
                    q.recover_src_replica_rank == q.replica_rank
                    or q.recover_dst_replica_ranks
                )
            )
            or any(
                rank < 0 or rank >= len(q.replica_ids) or rank == q.replica_rank
                for rank in q.recover_dst_replica_ranks
            )
        ):
            raise RestartRequiredError(
                "inconsistent L0 membership, step or heal assignment"
            )
        if self._elastic and q.replica_ids != self._members:
            logger.info(
                "L0 elastic step=%d participants=%s rank=%d returning=%s",
                step,
                q.replica_ids,
                q.replica_rank,
                returning,
            )
        self._members = q.replica_ids
        cert = q.commit_certificate
        if state_id != self._baseline_id:
            # 迟到恢复只以原证身份校验。传输使用新一轮的 epoch。
            cert = cert or self._certificate
            if cert is None:
                raise RestartRequiredError("missing certificate for recovery state")
            self._validate_certificate(cert, step, state_id, current=False)
            if self._elastic and not (
                0 < cert.attempt_epoch < key.attempt_epoch
                and 0 < cert.quorum_id <= q.quorum_id
            ):
                raise RestartRequiredError("invalid elastic certificate generation")
        elif cert is not None:
            raise RestartRequiredError("unexpected certificate for baseline")
        if q.recovery_required and not bootstrap:
            budget = budget or RecoveryBudget()
            budget.tighten(q.elapsed_ms)
            budget.start("PG rebuild", 3)
            logger.info(
                "L0 quorum step=%d epoch=%d quorum=%d elapsed_ms=%d monotonic_ns=%d",
                step,
                key.attempt_epoch,
                q.quorum_id,
                budget.elapsed_ms,
                monotonic_ns(),
            )
        if q.quorum_id != self._quorum_id:
            if q.quorum_id <= self._quorum_id:
                raise RestartRequiredError("stale process group generation")
            self.backend.reconfig_transport(q)
        elif q.recovery_required:
            raise RestartRequiredError("missing bilateral process group rebuild")
        self._quorum_id = q.quorum_id
        self._epoch = key.attempt_epoch
        self._key = key
        self._certificate = cert
        self._participating_replica_rank = q.replica_rank
        self._participating_replica_world_size = q.replica_world_size
        self._errored = None
        # 继承的 ManagedProcessGroup 只对已完成的同步会合可见。
        self._quorum_future = Future()
        self._quorum_future.set_result(None)
        if q.recovery_required:
            if bootstrap:
                budget = RecoveryBudget(bootstrap=self._quorum_timeout)
            else:
                assert budget is not None
                budget.start("transfer and ACK", 10)
            logger.info(
                "L0 PG ready step=%d epoch=%d monotonic_ns=%d",
                step,
                self._epoch,
                monotonic_ns(),
            )
            if plan and plan.step_action != "FINISH_LOCAL":
                self.adapter.reset_transient_state()
            if q.heal or q.recover_dst_replica_ranks:
                self._transfer(q, step, state_id, cert, budget, returning=returning)
            if position is not None:
                self.adapter.restore_data_position(position)
            if (
                self._step != step
                or self.committed_id != state_id
                or self.backend.errored() is not None
                or not self.backend.is_device_healthy()
            ):
                raise RestartRequiredError("state or device not ready at recovery ACK")
            self._client.sync_group_failure(
                self._group_rank, key, "RECOVERED", state_id, budget.timeout()
            )
            budget.remaining()
            self._published = True
            logger.info(
                "L0 %s step=%d epoch=%d elapsed_ms=%d monotonic_ns=%d",
                "bootstrap" if bootstrap else "T4",
                step,
                self._epoch,
                budget.elapsed_ms,
                monotonic_ns(),
            )
        # 仅在下一版状态已获得全体确认后记录 T5。末步前滚没有下一步时保留 T4。
        if self._awaiting_resume is not None and step > self._awaiting_resume[0]:
            logger.info(
                "L0 T5 step=%d elapsed_ms=%d monotonic_ns=%d",
                step,
                int((monotonic() - self._awaiting_resume[1]) * 1000),
                monotonic_ns(),
            )
            self._awaiting_resume = None
        if (
            not bootstrap
            and q.recovery_required
            and budget is not None
            and self._awaiting_resume is None
        ):
            self._awaiting_resume = (step, budget.origin)

    def _transfer(
        self,
        q: native.QuorumResult,
        step: int,
        state_id: str,
        cert: native.CommitCertificate | None,
        budget: RecoveryBudget,
        *,
        returning: bool = False,
    ) -> None:
        source = q.recover_src_replica_rank if q.heal else q.replica_rank
        if source is None or source not in range(len(self._members)):
            raise RestartRequiredError("invalid recovery source")
        source_id = self._members[source]
        if cert and source_id not in cert.member_set:
            raise RestartRequiredError("source not in original certificate")
        meta = SnapshotMetadata(
            self.run_id,
            self.incarnation_id,
            step,
            state_id,
            cert.certificate_id if cert else None,
            source_id,
            self._group_rank,
            self._group_world_size,
            self._epoch,
            self._quorum_id,
        )
        if q.heal:
            # 第一笔写入前封锁源资格。部分接收失败后绝不再次参与本代。
            self._published = False
            state = self._transport.receive_state(
                source, meta, self.adapter.capture_state("target"), budget
            )
            if (
                self._elastic
                and state.manager["batches_committed"] != step * self._min_replica_size
            ):
                raise RestartRequiredError("inconsistent elastic batch progress")
            if returning and step > self._step:
                cast(ElasticStateAdapter, self.adapter).restore_elastic_state(state)
            else:
                self.adapter.restore_committed_state(state)
            self._step = step
            self.committed_id = state_id
            self._batches_committed = state.manager["batches_committed"]
            self._freeze()
        else:
            state = self.adapter.capture_state("full")
            if not self._published or state.manager != self.state_dict():
                raise RestartRequiredError(
                    "exported state conflicts with committed counters"
                )
            self._transport.send_state(q.recover_dst_replica_ranks, meta, state, budget)

    def begin_attempt(self) -> AttemptContext:
        if self._elastic and self._step >= self._elastic[1]:
            raise RestartRequiredError("cannot train beyond the elastic final step")
        self._attempt_id += 1
        self._decision = None
        self._notified = None
        self.context = AttemptContext(
            self._step,
            self._attempt_id,
            self._epoch,
            self._quorum_id,
            self._key.commit_id,
            self._batches_committed,
            self.num_participants(),
        )
        return self.context

    def monitor(self) -> None:
        # RPC 在原生侧释放 GIL。健康轮次签证后同一调用自然结束。
        def watch(key: native.StepIdentity) -> None:
            # 长轮次续订，控制面断开或作业退出时不让旧监视线程阻塞 shutdown。
            interval = min(self._quorum_timeout, timedelta(milliseconds=1500))
            while key.attempt_epoch == self._epoch and not self._terminal:
                try:
                    if self.backend.errored() is not None:
                        # 训练线程可能还卡在设备调用内。仅否决当前轮，清理和写入仍归训练线程。
                        self._notified = monotonic()
                        result = self._client.report_error(
                            self._group_rank, key, 3000, interval
                        )
                    else:
                        try:
                            result = self._client.watch_abort(key, interval)
                        except TimeoutError:
                            continue
                except Exception as error:
                    if key.attempt_epoch == self._epoch and not self._terminal:
                        self.backend.abort_inflight(2.0)
                        raise RestartRequiredError(
                            "L0 lost abort notification channel"
                        ) from error
                    return
                if (
                    key.attempt_epoch == self._epoch
                    and not self._terminal
                    and result.vote_closed
                    and result.certificate is None
                ):
                    self._notified = self._notified or monotonic()
                    self.backend.abort_inflight(2.0)
                return

        self._watch = self._executor.submit(watch, self._key)

    def _join_monitor(self, timeout: float) -> None:
        if self._watch is not None:
            self._watch.result(timeout=timeout)
            self._watch = None

    def _observe(self, result: native.CommitDecision) -> bool:
        if not result.vote_closed:
            raise RestartRequiredError("commit decision is UNKNOWN")
        cert = result.certificate
        if cert is not None:
            self._validate_certificate(
                cert, self.context.step + 1, self.context.commit_id, current=True
            )
            self._certificate = cert
        if self._decision is not None and self._decision != (cert is not None):
            raise RestartRequiredError("conflicting commit replies")
        self._decision = self.context.commit_authorized = cert is not None
        return self._decision

    def should_commit(self, timeout: timedelta | None = None) -> bool:
        if self._decision is not None:
            return self._decision
        if not self.context.inputs_sealed or not self.context.valid:
            raise RestartRequiredError("cannot vote before sealing local inputs")
        if self._watch is not None and self._watch.done():
            self._join_monitor(0)
        accepted = self.errored() is None and self.backend.errored() is None
        try:
            with torch.profiler.record_function("torchft::authorize_commit"):
                reply = self._client.authorize_commit(
                    self._group_rank, self._key, accepted, timeout or self._timeout
                )
        except TimeoutError as error:
            raise TorchFTCommitTimeoutError("commit reply lost") from error
        return self._observe(reply)

    def prepare(self, *, finishing: bool = False) -> None:
        ctx = self.context
        if not ctx.commit_authorized or not ctx.optimizer_finished:
            raise RestartRequiredError("unfinished local update")
        self._join_monitor(2)
        result = self._client.sync_group_failure(
            self._group_rank,
            self._key,
            "FINISHED" if finishing else "PREPARED",
            ctx.commit_id,
            self._budget.timeout() if self._budget else self._timeout,
        )
        if result.interrupted:
            raise VoteRejected("local peer interrupted before Prepared")
        if self._certificate is None:
            raise RestartRequiredError("missing authorization")
        self._validate_certificate(
            self._certificate, ctx.step + 1, ctx.commit_id, current=True
        )
        ctx.commit_decided = True

    def commit(self) -> int:
        ctx = self.context
        if not ctx.commit_decided or ctx.commit_id != self._key.commit_id:
            raise RestartRequiredError("commit is not decided for this attempt")
        if self.committed_id == ctx.commit_id:
            return self._step
        if self._step != ctx.step or self._batches_committed != ctx.base_batches:
            raise RestartRequiredError("conflicting progress counters")
        self._published = False
        self._step = ctx.step + 1
        # 弹性缩容只改变工作分配，每步仍消耗初始全局批量。
        self._batches_committed = ctx.base_batches + (
            self._min_replica_size if self._elastic else ctx.participants
        )
        self.committed_id = ctx.commit_id
        self._freeze()
        self._client.sync_group_failure(
            self._group_rank,
            self._key,
            "PUBLISHED",
            ctx.commit_id,
            self._budget.timeout() if self._budget else self._timeout,
        )
        self._published = ctx.published = True
        self.consecutive_failures = 0
        logger.info(
            "L0 committed step=%d batches=%d commit_id=%s",
            self._step,
            self._batches_committed,
            ctx.commit_id,
        )
        return self._step

    def signal_failure(self, error: Exception) -> Failure:
        ctx = self.context
        started = self._notified or monotonic()
        mapped = self.backend.classify_error(error)
        kind, dirty = mapped or (
            FailureKind.PYTHON_ERROR,
            isinstance(error, DirtyStateError),
        )
        # 优化器部分写入会改变恢复动作，不能因此丢掉已经消耗的设备检测预算。
        detection = (
            3.0
            if kind in (FailureKind.DEVICE_ERROR, FailureKind.COLLECTIVE_TIMEOUT)
            else 0.0
        )
        if isinstance(error, TorchFTCommitTimeoutError):
            kind = FailureKind.COMMIT_TIMEOUT
        elif isinstance(error, VoteRejected):
            kind = FailureKind.COMMIT_REJECTED
        elif ctx.optimizer_started and not ctx.optimizer_finished:
            kind, dirty = FailureKind.OPTIMIZER_PARTIAL, True
        budget = self._budget = RecoveryBudget(monotonic() - started + detection)
        logger.warning(
            "L0 T1 step=%d epoch=%d kind=%s monotonic_ns=%d error_type=%s",
            ctx.step,
            self._epoch,
            kind.name,
            int(started * 1e9),
            type(error).__name__,
            exc_info=error if not isinstance(error, VoteRejected) else None,
        )
        budget.start("execution exit", 2 - (monotonic() - started))
        # 原轮未决不能按 pre 处理。仅在取到确切结果后才允许继续。
        if kind == FailureKind.COMMIT_TIMEOUT and not self._observe(
            self._client.get_commit_certificate(self._key, budget.timeout())
        ):
            kind = FailureKind.COMMIT_REJECTED
        result = self._client.report_error(
            self._group_rank, self._key, budget.elapsed_ms, budget.timeout()
        )
        post = self._observe(result)
        self._join_monitor(budget.remaining())
        ctx.valid = False
        return Failure(
            kind,
            ctx.step,
            ctx.attempt_epoch,
            "post" if post else "pre",
            dirty
            or isinstance(error, DirtyStateError)
            or (ctx.optimizer_started and not ctx.optimizer_finished),
            not self.backend.is_device_healthy(),
            self.backend.is_device_recoverable(),
            error,
        )

    def handle_failure(self, failure: Failure) -> RecoveryPlan:
        ctx = self.context
        if failure.attempt_epoch != ctx.attempt_epoch or failure.step != ctx.step:
            raise RestartRequiredError("failure belongs to another attempt")
        plan_id = f"{ctx.commit_id}/{ctx.transport_epoch}"
        if self._last_plan is not None and self._last_plan.plan_id == plan_id:
            return self._last_plan
        assert self._budget is not None
        status = self._client.sync_group_failure(
            self._group_rank,
            self._key,
            "FAILED",
            ctx.commit_id,
            self._budget.timeout(),
            dirty=failure.dirty,
            need_device_recovery=failure.need_device_recovery,
            recoverable=failure.recoverable,
            can_finish=ctx.inputs_sealed,
            optimizer_finished=ctx.optimizer_finished,
        )
        self._budget.start(
            "device and rendezvous", min(10, 15 - self._budget.elapsed_ms / 1000)
        )
        self._exited_at = monotonic()
        logger.warning(
            "L0 T2 plan=%s elapsed_ms=%d monotonic_ns=%d window=%s dirty=%s "
            "need_device_recovery=%s recoverable=%s can_finish=%s",
            plan_id,
            self._budget.elapsed_ms,
            int(self._exited_at * 1e9),
            failure.window,
            status.dirty,
            status.need_device_recovery,
            status.recoverable,
            status.can_finish,
        )
        self.consecutive_failures += 1
        if (
            failure.window == "unknown"
            or not status.recoverable
            or self.consecutive_failures > self.max_consecutive
        ):
            raise RestartRequiredError(
                f"L0 unavailable for {plan_id} failures={self.consecutive_failures}"
            )
        need_device = status.need_device_recovery
        if failure.window == "pre":
            plan = RecoveryPlan(
                plan_id,
                "RETRY_SAME_STEP",
                "RESTORE_S_K" if status.dirty else "KEEP_STATE",
                ctx.step,
                self.committed_id,
                need_device,
            )
        elif status.dirty or need_device or not status.can_finish:
            plan = RecoveryPlan(
                plan_id,
                "CONTINUE_NEXT_STEP",
                "RESTORE_S_K1",
                ctx.step + 1,
                ctx.commit_id,
                need_device,
            )
        else:
            plan = RecoveryPlan(
                plan_id,
                "FINISH_LOCAL",
                "KEEP_STATE",
                ctx.step + 1,
                ctx.commit_id,
                False,
            )
        self._last_plan = plan
        if plan.dirty:
            self._published = False
        logger.warning(
            "L0 plan=%s action=%s state=%s device=%s",
            plan_id,
            plan.step_action,
            plan.state_action,
            need_device,
        )
        return plan

    def rejoin_quorum_for_recovery(
        self, plan: RecoveryPlan, error: Exception, position=None
    ) -> None:
        assert self._budget is not None
        detach = (
            self._elastic is not None
            and self.context.participants > 1
            and (plan.dirty or plan.need_device_recovery)
        )
        if detach:
            self._published = False
            ack = self._request_quorum(
                plan.state_step,
                plan.commit_id,
                dirty=True,
                rejoining=True,
                phase="REPAIRING",
            )
            if not ack.detached or ack.attempt is not None:
                raise RestartRequiredError("elastic departure was not acknowledged")
            logger.info("L0 elastic detached plan=%s", plan.plan_id)
        if plan.need_device_recovery:
            self.backend.begin_device_recovery()
            if not self.backend.ack_stop_and_wait_device_ready(
                error, self._budget.remaining()
            ):
                raise RestartRequiredError("device recovery failed")
        self._budget.remaining()
        ready = monotonic() if plan.need_device_recovery else self._exited_at
        logger.info(
            "L0 T3 plan=%s elapsed_ms=%d monotonic_ns=%d",
            plan.plan_id,
            int((ready - self._budget.origin) * 1000),
            int(ready * 1e9),
        )
        self._rendezvous(plan, position, returning=detach)
        self._prepared_quorum_step = self._step
        if self._step != plan.state_step and not (
            detach and self._step > plan.state_step
        ):
            raise RestartRequiredError("unexpected recovery receipt")
        if self._step > self.context.step:
            self.consecutive_failures = 0
        self._budget = None

    def terminate(self) -> None:
        if self._terminal:
            return
        self._terminal = True
        self._prepared_quorum_step = None
        self._published = False
        self._budget = None
        if self._epoch:
            # 即使本地决定退出，也应唤醒尚在计算或投票的同伴。迟到的否决不能撤销原证。
            try:
                self._client.report_error(
                    self._group_rank, self._key, 0, timedelta(milliseconds=500)
                )
            except Exception:
                logger.warning("L0 terminal notification failed", exc_info=True)
