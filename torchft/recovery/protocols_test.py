# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""入口处拒绝不兼容的契约，收到重复通知时不延长预算。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from torchft.recovery import (
    DataPosition,
    RecoveryState,
    RecoveryStateAdapter,
    RestartRequiredError,
    StepRecoveryRunner,
    TransportRecoveryBackend,
)
from torchft.recovery.budget import RecoveryBudget
from torchft.recovery.protocols import check_protocol


@pytest.mark.parametrize("contract", [RecoveryStateAdapter, TransportRecoveryBackend])
def test_missing_methods_wrong_signature_and_stale_version_are_rejected(contract):
    instance = SimpleNamespace(PROTOCOL_VERSION=0)
    with pytest.raises(ValueError, match="version"):
        check_protocol(instance, contract)
    instance.PROTOCOL_VERSION = 1
    with pytest.raises(TypeError, match="missing"):
        check_protocol(instance, contract)
    instance.begin_attempt = lambda x, y: None
    with pytest.raises(TypeError, match="begin_attempt"):
        check_protocol(instance, contract)


@pytest.mark.parametrize(
    "slot",
    [
        "capture_state",
        "restore_data_position",
        "mark_optimizer_update_started",
        "reset_transient_state",
        "freeze_committed_state_bundle",
    ],
)
def test_each_state_binding_is_checked_before_use(slot):
    adapter = Mock(spec=RecoveryStateAdapter)
    adapter.PROTOCOL_VERSION = 1
    check_protocol(adapter, RecoveryStateAdapter)
    setattr(adapter, slot, None)
    with pytest.raises(TypeError, match=slot):
        check_protocol(adapter, RecoveryStateAdapter)


@pytest.mark.parametrize("slot", ["step_fn", "optimizer_step_fn", "on_commit"])
@pytest.mark.parametrize("kind", ["arity", "coroutine", "generator"])
def test_incompatible_callbacks_cannot_enter_an_attempt(slot, kind):
    async def asynchronous(*args):
        pass

    def generator(*args):
        yield

    manager = Mock()
    runner = StepRecoveryRunner(manager, Mock())
    callbacks = {"step_fn": Mock(), "optimizer_step_fn": Mock(), "on_commit": Mock()}
    callbacks[slot] = {
        "arity": lambda x, y: None,
        "coroutine": asynchronous,
        "generator": generator,
    }[kind]
    with pytest.raises(RestartRequiredError, match=slot):
        runner.run_step(0, **callbacks)
    manager.terminate.assert_called_once_with()
    manager.hold_before_step.assert_not_called()
    manager.should_commit.assert_not_called()


def test_snapshot_rejects_foreign_cursor_and_inconsistent_versions():
    cursor = DataPosition(3, 8, 0, "cross_replica_logical")
    state = RecoveryState(
        1,
        8,
        {"committed_step": 8},
        {"step": 8, "batches_committed": 16},
        {},
        {},
        {},
        cursor,
        {},
    )
    state.validate(8)
    for invalid in (
        state._replace(schema_version=2),
        state._replace(manager={"step": 7, "batches_committed": 16}),
        state._replace(data=replace(cursor, micro_index=1)),
        state._replace(data=replace(cursor, local_dp_rank=0)),
        state._replace(data=replace(cursor, loader_state={"shard": "0"})),
        state._replace(data=replace(cursor, next_unit_index=9)),
    ):
        with pytest.raises(ValueError, match="cursor"):
            invalid.validate(8)


def test_repeated_notifications_do_not_reset_recovery_deadline():
    with patch("torchft.recovery.budget.monotonic", return_value=10.0) as clock:
        budget = RecoveryBudget(elapsed=2)
        assert budget.remaining() == 13
        budget.tighten(4000)
        clock.return_value = 11
        budget.tighten(100)
        assert budget.remaining() == 10
        clock.return_value = 20
        budget.start("PG", 3)
        clock.return_value = 22
        budget.start("D2D", 10)
        clock.return_value = 32
        with pytest.raises(RestartRequiredError, match="D2D"):
            budget.remaining()
