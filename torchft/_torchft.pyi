# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from datetime import timedelta
from typing import Hashable, List, Optional

RECOVERY_PROTOCOL_VERSION: int
ELASTIC_RECOVERY_PROTOCOL_VERSION: int

class StepIdentity:
    run_id: str
    incarnation_id: int
    base_step: int
    attempt_epoch: int
    quorum_id: int
    commit_id: str

class CommitCertificate:
    certificate_id: str
    run_id: str
    incarnation_id: int
    base_step: int
    target_step: int
    attempt_epoch: int
    commit_id: str
    quorum_id: int
    member_set: list[str]
    producer: str
    produced_at: int
    checksum: str
    def valid_checksum(self) -> bool: ...

class CommitDecision:
    vote_closed: bool
    certificate: Optional[CommitCertificate]

class GroupResult:
    interrupted: bool
    dirty: bool
    need_device_recovery: bool
    recoverable: bool
    can_finish: bool

class ManagerClient:
    def __init__(self, addr: str, connect_timeout: timedelta) -> None: ...
    def _quorum(
        self,
        group_rank: int,
        step: int,
        checkpoint_metadata: str,
        shrink_only: bool,
        timeout: timedelta,
        commit_failures: int,
        reconfigure_handle: str,
        init_sync: bool = True,
    ) -> QuorumResult: ...
    def _checkpoint_metadata(self, rank: int, timeout: timedelta) -> str: ...
    def recovery_quorum(
        self,
        group_rank: int,
        step: int,
        reconfigure_handle: str,
        timeout: timedelta,
        *,
        run_id: str,
        incarnation_id: int,
        previous_epoch: int,
        commit_id: str,
        replicas: int,
        dirty: bool,
        source_ready: bool,
        rejoining: bool,
        elapsed_ms: int,
        elastic: tuple[int, int, str] | None = ...,
    ) -> QuorumResult: ...
    def authorize_commit(
        self,
        group_rank: int,
        attempt: StepIdentity,
        vote_commit: bool,
        timeout: timedelta,
    ) -> CommitDecision: ...
    def get_commit_certificate(
        self, attempt: StepIdentity, timeout: timedelta
    ) -> CommitDecision: ...
    def report_error(
        self,
        group_rank: int,
        attempt: StepIdentity,
        elapsed_ms: int,
        timeout: timedelta,
    ) -> CommitDecision: ...
    def watch_abort(
        self, attempt: StepIdentity, timeout: timedelta
    ) -> CommitDecision: ...
    def sync_group_failure(
        self,
        group_rank: int,
        attempt: StepIdentity,
        phase: str,
        state_id: str,
        timeout: timedelta,
        *,
        dirty: bool = False,
        need_device_recovery: bool = False,
        recoverable: bool = True,
        can_finish: bool = False,
        optimizer_finished: bool = False,
    ) -> GroupResult: ...
    def should_commit(
        self,
        group_rank: int,
        step: int,
        should_commit: bool,
        timeout: timedelta,
    ) -> bool: ...

class QuorumResult:
    attempt: Optional[StepIdentity]
    commit_certificate: Optional[CommitCertificate]
    recovery_required: bool
    elapsed_ms: int
    detached: bool
    quorum_id: int
    replica_rank: int
    replica_world_size: int
    recover_src_manager_address: str
    recover_src_replica_rank: Optional[int]
    recover_dst_replica_ranks: List[int]
    store_address: str
    max_step: int
    max_replica_rank: Optional[int]
    max_world_size: int
    heal: bool
    commit_failures: int
    replica_ids: list[str]
    reconfigure_handles: list[str]

class ManagerServer:
    def __init__(
        self,
        replica_id: str,
        lighthouse_addr: str,
        hostname: str,
        bind: str,
        store_addr: str,
        world_size: int,
        heartbeat_interval: timedelta,
        connect_timeout: timedelta,
        quorum_retries: int,
    ) -> None: ...
    def address(self) -> str: ...
    def shutdown(self) -> None: ...

class LighthouseServer:
    def __init__(
        self,
        bind: str,
        min_replicas: int,
        join_timeout_ms: Optional[int] = None,
        quorum_tick_ms: Optional[int] = None,
        heartbeat_timeout_ms: Optional[int] = None,
    ) -> None: ...
    def address(self) -> str: ...
    def shutdown(self) -> None: ...

@dataclass
class QuorumMember:
    replica_id: str
    address: str
    store_address: str
    step: int
    world_size: int
    shrink_only: bool
    data: Optional[dict[Hashable, object]] = None

@dataclass
class Timestamp:
    seconds: int
    nanos: int

@dataclass
class Quorum:
    quorum_id: str
    participants: List[QuorumMember]
    created: Timestamp

@dataclass
class LighthouseClient:
    addr: str
    connect_timeout: timedelta

    def quorum(
        self,
        replica_id: str,
        timeout: timedelta,
        address: Optional[str] = None,
        store_address: Optional[str] = None,
        step: Optional[int] = None,
        world_size: Optional[int] = None,
        shrink_only: Optional[bool] = None,
        data: Optional[dict[Hashable, object]] = None,
    ) -> Quorum: ...
    def heartbeat(
        self,
        replica_id: str,
        timeout: timedelta = timedelta(seconds=5),
    ) -> None: ...
