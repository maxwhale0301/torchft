# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""真实 Rust 控制面、TCPStore 和 Gloo。每个线程独占一个逻辑 rank。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier, Event
from time import sleep
from typing import ClassVar
from unittest.mock import patch

import pytest
import torch
from torch.distributed import TCPStore
from torchft import ProcessGroupGloo
from torchft._torchft import LighthouseServer
from torchft.process_group import ReconfigureOptions
from torchft.recovery import (
    CommittedStateBundle,
    DataPosition,
    DirtyStateError,
    FailureKind,
    ManagerEx,
    RecoveryState,
    RestartRequiredError,
    StepRecoveryRunner,
)


TIMEOUT = timedelta(seconds=5)


class GlooBackend:
    PROTOCOL_VERSION: ClassVar[int] = 1

    def __init__(self):
        self.pg = ProcessGroupGloo(timeout=TIMEOUT)
        self.generations = []
        self.stops = 0
        self.updates = 0

    def begin_attempt(self):
        pass

    def classify_error(self, error):
        return None

    def errored(self):
        return None

    def run_optimizer_update(self, update_fn):
        self.updates += 1
        update_fn()

    def abort_inflight(self, timeout_s):
        self.stops += 1

    def begin_device_recovery(self):
        raise AssertionError("Gloo should not stop a device")

    def ack_stop_and_wait_device_ready(self, error, timeout_s):
        return False

    def reconfig_transport(self, quorum):
        opts = ReconfigureOptions()
        opts.uuid = quorum.quorum_id
        opts.handles = quorum.reconfigure_handles
        opts.timeout = TIMEOUT
        self.pg.reconfigure(opts).wait()
        self.generations.append(quorum.quorum_id)

    def is_device_healthy(self):
        return True

    def is_device_recoverable(self):
        return True


class RankState:
    """模拟框架的本地数据分片、共用 storage 的参数视图和标量学习率。"""

    PROTOCOL_VERSION: ClassVar[int] = 1
    runner: StepRecoveryRunner

    def __init__(self, manager, group, rank):
        self.manager = manager
        self.group = group
        self.rank = rank
        self.cursor = 0
        self.storage = torch.full((6,), float(group + 10))
        self.weight = self.storage[1:-1]
        self.weight.fill_(rank)
        self.moment = torch.zeros(2)
        self.lr_step = 0
        self.attempts = []
        self.logs = []
        self.healed = []

    def begin_attempt(self, step):
        assert self.cursor == step == self.manager.current_step()

    def invalidate_attempt(self, failure):
        assert not self.manager.context.valid

    def capture_data_position(self):
        return DataPosition(
            0,
            self.cursor,
            0,
            "local_shard",
            self.group * 2 + self.rank,
            {"cursor": self.cursor},
        )

    def restore_data_position(self, position):
        assert position.local_dp_rank == self.group * 2 + self.rank
        self.cursor = position.loader_state["cursor"]

    def capture_state(self, kind):
        s = self.manager.current_step()
        return RecoveryState(
            1,
            s,
            {"committed_step": s},
            self.manager.state_dict(),
            {"weight": self.weight, "alias": self.weight},
            {"moment": self.moment},
            {"epoch": self.lr_step},
            DataPosition(0, s, 0, "cross_replica_logical"),
            {},
        )

    def restore_committed_state(self, state):
        assert state.data.loader_state is None
        assert state.model["weight"] is self.weight
        self.lr_step = state.scheduler["epoch"]
        self.healed.append(state.step)

    def mark_optimizer_update_started(self):
        assert self.manager.context.commit_authorized

    def mark_optimizer_update_finished(self):
        assert self.lr_step == self.manager.current_step() + 1

    def freeze_committed_state_bundle(self, committed_step):
        return CommittedStateBundle(
            committed_step,
            self.manager.committed_id,
            self.manager.batches_committed(),
            0,
            0,
            {},
            committed_step,
        )

    def reset_transient_state(self):
        pass

    def compute(self):
        self.attempts.append(self.cursor)
        self.cursor += 1

    def update(self):
        self.weight.add_(1)
        self.moment.add_(2)
        self.lr_step += 1


@pytest.fixture
def ranks(request):
    groups = getattr(request, "param", 2)
    lighthouse = LighthouseServer("[::]:0", min_replicas=groups)
    stores = [
        TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        for _ in range(groups)
    ]
    states = []
    try:
        for group in range(groups):
            for rank in range(2):
                backend = GlooBackend()
                manager = ManagerEx(
                    pg=backend.pg,
                    backend=backend,
                    device=torch.device("cpu"),
                    run_id="l0",
                    incarnation_id=7,
                    replica_index=group,
                    rank=rank,
                    min_replica_size=groups,
                    world_size=2,
                    hostname="127.0.0.1",
                    store_addr="127.0.0.1",
                    store_port=stores[group].port,
                    lighthouse_addr=lighthouse.address(),
                    timeout=TIMEOUT,
                    quorum_timeout=TIMEOUT,
                    init_sync=False,
                )
                state = RankState(manager, group, rank)
                state.runner = StepRecoveryRunner(manager, state)
                states.append(state)
        yield states
    finally:
        for s in reversed(states):
            s.manager.shutdown()
            s.manager.backend.pg.shutdown()
        lighthouse.shutdown()


def run_all(states, function):
    with ThreadPoolExecutor(max_workers=len(states)) as pool:
        return list(pool.map(function, states))


def run_one(s):
    return s.runner.run_step(
        s.manager.current_step(), s.compute, s.update, s.logs.append
    )


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "same_step_dirty"])
def test_pre_failure_replays_local_data_without_skipping_lr(ranks, dirty):
    target = ranks[-1]
    compute = target.compute
    # 设备判定本次通信可重用，不能抹掉适配器显式报告的持久状态污染。
    target.manager.backend.classify_error = lambda error: (
        FailureKind.DEVICE_ERROR,
        False,
    )

    def fail_once():
        compute()
        if len(target.attempts) == 1:
            if dirty:
                target.weight.fill_(111)
                raise DirtyStateError("damaged local state")
            raise RuntimeError("interrupted backward")

    target.compute = fail_once
    run_all(ranks, run_one)
    run_all(ranks, run_one)

    for s in ranks:
        assert s.attempts == [0, 0, 1]
        assert s.logs == [1, 2]
        assert s.cursor == s.lr_step == s.manager.backend.updates == 2
        assert s.healed == ([0] if dirty and s.group else [])
        assert s.manager.state_dict() == {"step": 2, "batches_committed": 4}
        assert s.manager.backend.generations == [1, 2]
        assert s.manager.backend.stops == 1
        assert s.weight.tolist() == [s.rank + 2] * 4
        assert s.storage[[0, -1]].tolist() == [s.group + 10] * 2


def test_replica_names_sort_in_numeric_rank_order():
    from torchft.recovery.manager_ex import _replica_name

    names = [_replica_name(i, 101) + ":unique" for i in range(101)]
    assert [int(name.split(":")[0][5:]) for name in sorted(names)] == list(range(101))


@pytest.mark.parametrize("ranks", [3, 4], indirect=True)
def test_initial_fanout_and_multiple_partial_writes(ranks):
    for s in ranks:
        s.manager._init_sync = True
        s.weight.fill_(100 * s.group + s.rank)

    def train(s):
        def update():
            assert s.weight.tolist() == [s.rank] * 4
            if s.group in (1, 2) and s.rank == 0:
                s.moment.fill_(-1)
                raise RuntimeError("partial write")
            s.update()

        s.runner.run_step(0, s.compute, update, s.logs.append)
        run_one(s)
        s.manager.prepare_next_step()

    run_all(ranks, train)
    for s in ranks:
        assert s.healed == ([0] if s.group else []) + ([1] if s.group in (1, 2) else [])
        assert s.weight.tolist() == [s.rank + 2] * 4
        assert s.moment.tolist() == [4, 4]
        assert s.lr_step == s.cursor == 2
        assert s.manager.batches_committed() == len(ranks)
        assert s.logs == [1, 2]


def test_partial_optimizer_write_heals_whole_group_and_retains_local_data(ranks):
    def partial():
        ranks[-1].weight.fill_(-20)
        ranks[-1].moment.fill_(-5)
        raise RuntimeError("partial optimizer write")

    def train(s):
        update = partial if s is ranks[-1] else s.update
        outcome = s.runner.run_step(0, s.compute, update, s.logs.append)
        run_one(s)
        return outcome.kind

    results = run_all(ranks, train)
    assert results == ["COMMITTED", "COMMITTED", "HEALED_FORWARD", "HEALED_FORWARD"]
    for s in ranks:
        assert s.healed == ([1] if s.group else [])
        assert s.attempts == [0, 1]
        assert s.logs == [1, 2]
        assert s.lr_step == s.cursor == 2
        assert s.weight.tolist() == [s.rank + 2] * 4
        assert s.moment.tolist() == [4, 4]
        assert s.manager.state_dict() == {"step": 2, "batches_committed": 4}
        assert s.manager.backend.generations == [1, 2]


def test_lost_authorization_reply_finishes_original_update_once(ranks):
    # 在真实控制面签证后，仅丢失一个组的训练线程收到的回复。
    for s in ranks[2:]:
        client = s.manager._client

        def lost(*args, client=client, **kwargs):
            client.authorize_commit(*args, **kwargs)
            raise TimeoutError("lost reply")

        wrapper = patch.object(s.manager, "_client", wraps=client)
        proxy = wrapper.start()
        proxy.authorize_commit.side_effect = lost
        s.wrapper = wrapper

    def train(s):
        try:
            outcome = run_one(s)
            s.manager.hold_before_step(1)
            return outcome.kind
        finally:
            if s.group:
                s.wrapper.stop()

    assert run_all(ranks, train) == ["COMMITTED"] * 4
    for s in ranks:
        assert s.manager.backend.updates == 1
        assert s.attempts == [0]
        assert s.manager.current_step() == 1
        assert not s.healed


def test_both_groups_partial_write_without_source_requires_restart(ranks):
    def train(s):
        def fail():
            raise RuntimeError("partial")

        with pytest.raises(
            RestartRequiredError, match="no published clean recovery source"
        ):
            s.runner.run_step(0, s.compute, fail, s.logs.append)

    run_all(ranks, train)
    for s in ranks:
        assert s.logs == []
        assert s.attempts == [0]
        assert s.manager.current_step() == 0


def test_fourth_consecutive_failure_is_terminal(ranks):
    target = ranks[1]
    compute = target.compute

    def fail():
        compute()
        raise RuntimeError("deterministic pre-vote failure")

    target.compute = fail

    def run(s):
        with pytest.raises(RestartRequiredError, match="failures=4"):
            run_one(s)
        with pytest.raises(RestartRequiredError, match="terminal"):
            run_one(s)
        assert s.manager.consecutive_failures == 4
        assert s.manager.published_step is None
        assert s.manager.backend.generations == [1, 2, 3, 4]
        assert s.manager.backend.updates == 0
        assert s.attempts == [0] * 4 and not s.logs

    run_all(ranks, run)


def test_unknown_vote_cannot_be_replayed_or_publish(ranks):
    queried = Barrier(len(ranks), timeout=5)

    def run(s):
        client = s.manager._client

        def query(*args):
            result = client.get_commit_certificate(*args)
            assert not result.vote_closed and result.certificate is None
            queried.wait()
            return result

        with patch.object(s.manager, "_client", wraps=client) as proxy:
            proxy.authorize_commit.side_effect = TimeoutError("lost request")
            proxy.get_commit_certificate.side_effect = query
            with pytest.raises(RestartRequiredError, match="UNKNOWN"):
                run_one(s)
            proxy.get_commit_certificate.assert_called_once()
            proxy.report_error.assert_called_once()
        assert s.attempts == [0] and not s.logs
        assert s.manager.backend.updates == 0
        assert s.manager.published_step is None

    run_all(ranks, run)


@pytest.mark.parametrize("ranks", [1], indirect=True)
def test_single_replica_clean_retry_then_dirty_without_source(ranks):
    target = ranks[0]
    compute = target.compute

    def fail():
        compute()
        if len(target.attempts) == 1:
            raise RuntimeError("clean")
        if len(target.attempts) == 3:
            raise DirtyStateError("missing donor")

    target.compute = fail

    def run(s):
        run_one(s)
        with pytest.raises(
            RestartRequiredError, match="no published clean recovery source"
        ):
            run_one(s)
        assert s.manager.state_dict() == {"step": 1, "batches_committed": 1}
        assert s.attempts == [0, 0, 1]
        assert s.logs == [1] and not s.healed

    run_all(ranks, run)


def test_device_unavailable_before_capture_is_recovered_once_per_rank(ranks):
    def run(s):
        backend = s.manager.backend
        ready = s is not ranks[-1]
        actions = []

        def restart(error, timeout):
            nonlocal ready
            assert 0 < timeout <= 10
            actions.append("ready")
            ready = True
            return True

        backend.is_device_healthy = lambda: ready
        backend.begin_device_recovery = lambda: actions.append("begin")
        backend.ack_stop_and_wait_device_ready = restart
        run_one(s)
        assert actions == (["begin", "ready"] if s.group else [])
        assert s.attempts == ([0] if s is ranks[-1] else [0, 0])
        assert s.logs == [1] and s.manager.consecutive_failures == 0

    run_all(ranks, run)


def test_duplicate_commit_receipt_and_failed_metric_do_not_repeat_update(ranks):
    def run(s):
        def publish(step):
            s.logs.append(step)
            raise ValueError("metrics not available")

        outcome = s.runner.run_step(0, s.compute, s.update, publish)
        assert s.manager.commit() == outcome.committed_step == 1
        assert s.manager.batches_committed() == 2
        run_one(s)
        assert s.logs == [1, 2]
        assert s.attempts == [0, 1]
        assert s.manager.backend.updates == 2

    run_all(ranks, run)


@pytest.mark.parametrize("ranks", [1], indirect=True)
def test_healthy_slow_step_renews_abort_watch_without_veto(ranks):
    def train(s):
        def slow_compute():
            sleep(1.8)
            s.compute()

        s.runner.run_step(0, slow_compute, s.update, s.logs.append)
        assert s.manager.backend.stops == 0
        assert s.logs == [1] and s.attempts == [0]

    run_all(ranks, train)


def test_renewed_watch_can_veto_while_training_thread_is_blocked(ranks):
    failed = Event()
    notified = Event()
    blocked = ranks[-1].manager.backend
    blocked.errored = (
        lambda: TimeoutError("device blocked") if failed.is_set() else None
    )
    ranks[0].manager.backend.abort_inflight = lambda timeout_s: notified.set()

    def train(s):
        def compute():
            s.compute()
            if s is ranks[-1] and len(s.attempts) == 1:
                failed.set()
                assert notified.wait(4), "peer was not notified by the monitor"
                failed.clear()
                raise TimeoutError("device returned after abort")

        s.runner.run_step(0, compute, s.update, s.logs.append)
        assert s.logs == [1] and s.attempts == [0, 0]
        assert s.manager.backend.updates == 1

    run_all(ranks, train)
    assert notified.is_set()


@pytest.mark.parametrize("ranks", [1], indirect=True)
def test_freeze_failure_after_authorization_cannot_publish_or_repeat(ranks):
    def train(s):
        freeze = s.freeze_committed_state_bundle

        def fail(step):
            if step == 1:
                raise ValueError("bundle unavailable")
            return freeze(step)

        s.freeze_committed_state_bundle = fail
        with pytest.raises(RestartRequiredError, match="bundle unavailable"):
            run_one(s)
        assert s.manager.published_step is None
        with pytest.raises(RestartRequiredError, match="terminal"):
            run_one(s)
        assert s.manager.backend.updates == 1
        assert s.logs == [] and s.lr_step == 1

    run_all(ranks, train)
