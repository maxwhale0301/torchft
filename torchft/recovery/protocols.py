# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""L0 的训练状态与通信后端契约。领域对象只在实现端解包。"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from enum import auto, Enum
from typing import Any, Callable, ClassVar, Literal, NamedTuple, Protocol

from torchft._torchft import QuorumResult


PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class DataPosition:
    epoch: int
    next_unit_index: int
    micro_index: int
    scope: Literal["local_shard", "cross_replica_logical"]
    local_dp_rank: int | None = None
    loader_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class CommittedStateBundle:
    committed_step: int
    commit_id: str
    committed_batches: int
    epoch: int
    committed_ntokens_seen: int
    committed_rng_state: dict[str, Any]
    committed_unit_index: int


class RecoveryState(NamedTuple):
    schema_version: int
    step: int
    trainer: dict[str, Any]
    manager: dict[str, int]
    model: dict[str, Any]
    optimizer: dict[str, Any]
    scheduler: dict[str, Any]
    data: DataPosition
    aux: dict[str, Any]

    def validate(self, step: int) -> None:
        if (
            self.schema_version != PROTOCOL_VERSION
            or step < 0
            or self.step != step
            or self.manager["step"] != step
            or self.manager["batches_committed"] < 0
            or self.trainer["committed_step"] != step
            or self.data.epoch < 0
            or self.data.next_unit_index != step
            or self.data.micro_index != 0
            or self.data.scope != "cross_replica_logical"
            or self.data.local_dp_rank is not None
            or self.data.loader_state is not None
        ):
            raise ValueError("invalid recovery version or non-logical cursor")


@dataclass(frozen=True)
class SnapshotMetadata:
    run_id: str
    incarnation_id: int
    committed_step: int
    commit_id: str
    certificate_id: str | None
    source_replica_id: str
    group_rank: int
    group_world_size: int
    attempt_epoch: int
    transport_epoch: int
    schema_version: int = PROTOCOL_VERSION


@dataclass
class AttemptContext:
    step: int
    attempt_id: int
    attempt_epoch: int
    transport_epoch: int
    commit_id: str
    base_batches: int
    participants: int
    inputs_sealed: bool = False
    optimizer_started: bool = False
    optimizer_finished: bool = False
    commit_authorized: bool = False
    commit_decided: bool = False
    published: bool = False
    valid: bool = True


class FailureKind(Enum):
    PYTHON_ERROR = auto()
    COLLECTIVE_TIMEOUT = auto()
    DEVICE_ERROR = auto()
    COMMIT_REJECTED = auto()
    COMMIT_TIMEOUT = auto()
    OPTIMIZER_PARTIAL = auto()
    UNKNOWN = auto()


@dataclass(frozen=True)
class Failure:
    kind: FailureKind
    step: int
    attempt_epoch: int
    window: Literal["pre", "post", "unknown"]
    dirty: bool
    need_device_recovery: bool
    recoverable: bool
    error: Exception


@dataclass(frozen=True)
class RecoveryPlan:
    plan_id: str
    step_action: Literal["RETRY_SAME_STEP", "FINISH_LOCAL", "CONTINUE_NEXT_STEP"]
    state_action: Literal["KEEP_STATE", "RESTORE_S_K", "RESTORE_S_K1"]
    state_step: int
    commit_id: str
    need_device_recovery: bool

    @property
    def dirty(self) -> bool:
        return self.state_action != "KEEP_STATE"


@dataclass(frozen=True)
class StepOutcome:
    kind: Literal["COMMITTED", "HEALED_FORWARD"]
    committed_step: int


class RecoveryStateAdapter(Protocol):
    PROTOCOL_VERSION: ClassVar[int]

    def begin_attempt(self, step: int) -> None: ...
    def invalidate_attempt(self, failure: Failure) -> None: ...
    def capture_state(self, kind: Literal["full", "target"]) -> RecoveryState: ...
    def restore_committed_state(self, state: RecoveryState) -> None: ...
    def capture_data_position(self) -> DataPosition: ...
    def restore_data_position(self, position: DataPosition) -> None: ...
    def mark_optimizer_update_started(self) -> None: ...
    def mark_optimizer_update_finished(self) -> None: ...

    def freeze_committed_state_bundle(
        self, committed_step: int
    ) -> CommittedStateBundle: ...

    def reset_transient_state(self) -> None: ...


class ElasticStateAdapter(RecoveryStateAdapter, Protocol):
    """仅弹性模式要求框架能够将本地数据流推进到最新发布步。"""

    def restore_elastic_state(self, state: RecoveryState) -> None: ...


class TransportRecoveryBackend(Protocol):
    PROTOCOL_VERSION: ClassVar[int]

    def begin_attempt(self) -> None: ...

    def classify_error(
        self, error: BaseException
    ) -> tuple[FailureKind, bool] | None: ...

    def errored(self) -> BaseException | None: ...
    def run_optimizer_update(self, update_fn: Callable[[], None]) -> None: ...
    def abort_inflight(self, timeout_s: float) -> None: ...
    def begin_device_recovery(self) -> None: ...

    def ack_stop_and_wait_device_ready(
        self, error: BaseException | None, timeout_s: float
    ) -> bool: ...

    def reconfig_transport(self, quorum: QuorumResult) -> None: ...
    def is_device_healthy(self) -> bool: ...
    def is_device_recoverable(self) -> bool: ...


def check_callback(name: str, callback: object, arity: int) -> None:
    """回调必须在当前训练线程内执行完毕。异步函数或生成器会在未写入时返回。"""
    if not callable(callback):
        raise TypeError(f"missing {name}")
    for fn in (callback, type(callback).__call__):
        if (
            inspect.iscoroutinefunction(fn)
            or inspect.isasyncgenfunction(fn)
            or inspect.isgeneratorfunction(fn)
        ):
            raise TypeError(f"incompatible {name}: expected a synchronous callback")
    try:
        inspect.signature(callback).bind(*([None] * arity))
    except (ValueError, TypeError) as error:
        raise TypeError(f"incompatible {name}") from error


def check_protocol(implementation: object, protocol: type) -> None:
    if getattr(implementation, "PROTOCOL_VERSION", None) != PROTOCOL_VERSION:
        raise ValueError(f"incompatible {protocol.__name__} protocol version")
    for name, method in vars(protocol).items():
        if name.startswith("_") or not inspect.isfunction(method):
            continue
        check_callback(
            f"{protocol.__name__}.{name}",
            getattr(implementation, name, None),
            len(inspect.signature(method).parameters) - 1,
        )
