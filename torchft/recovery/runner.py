# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""串行执行三段训练回调。一次恢复中的二次失败一律终止。"""

from __future__ import annotations

import logging
from typing import Callable

from .exceptions import RestartRequiredError, VoteRejected
from .manager_ex import ManagerEx
from .protocols import check_callback, RecoveryStateAdapter, StepOutcome


logger = logging.getLogger(__name__)


class StepRecoveryRunner:
    def __init__(self, manager: ManagerEx, adapter: RecoveryStateAdapter) -> None:
        manager.bind(adapter)
        self.manager = manager
        self.adapter = adapter
        self.backend = manager.backend

    def _update(self, optimizer_step_fn: Callable[[], None]) -> None:
        ctx = self.manager.context
        if not ctx.commit_authorized or ctx.optimizer_started:
            raise RestartRequiredError("update without authorization or repeated write")
        self.adapter.mark_optimizer_update_started()
        ctx.optimizer_started = True
        self.backend.run_optimizer_update(optimizer_step_fn)
        self.adapter.mark_optimizer_update_finished()
        ctx.optimizer_finished = True

    def run_step(
        self,
        step: int,
        step_fn: Callable[[], None],
        optimizer_step_fn: Callable[[], None],
        on_commit: Callable[[int], None],
    ) -> StepOutcome:
        try:
            # 三个回调作为一个整体绑定。不能到已授权写入或已发布后才发现签名不兼容。
            check_callback("step_fn", step_fn, 0)
            check_callback("optimizer_step_fn", optimizer_step_fn, 0)
            check_callback("on_commit", on_commit, 1)
            return self._run(step, step_fn, optimizer_step_fn, on_commit)
        except BaseException as error:
            self.manager.terminate()
            if not isinstance(error, Exception) or isinstance(
                error, RestartRequiredError
            ):
                raise
            raise RestartRequiredError(
                f"L0 failed at base step {step}: {error}"
            ) from error

    def _run(
        self,
        step: int,
        step_fn: Callable[[], None],
        optimizer_step_fn: Callable[[], None],
        on_commit: Callable[[int], None],
    ) -> StepOutcome:
        manager = self.manager
        outcome = "COMMITTED"
        while True:
            # 没有成功会合就没有本轮身份，不能猜测授权结果或单边重配。
            manager.hold_before_step(step)
            ctx = manager.begin_attempt()
            position = None
            try:
                self.backend.begin_attempt()
                manager.monitor()
                if not self.backend.is_device_healthy():
                    raise RuntimeError("device not ready")
                self.adapter.begin_attempt(step)
                position = self.adapter.capture_data_position()
                step_fn()
                ctx.inputs_sealed = True
                if not manager.should_commit():
                    raise VoteRejected("step vote rejected")
                self._update(optimizer_step_fn)
                manager.prepare()
            except RestartRequiredError:
                raise
            except Exception as error:
                failure = manager.signal_failure(error)
                self.adapter.invalidate_attempt(failure)
                plan = manager.handle_failure(failure)
                if plan.step_action == "FINISH_LOCAL":
                    if not ctx.optimizer_finished:
                        self._update(optimizer_step_fn)
                    manager.prepare(finishing=True)
                    manager.commit()
                retry = plan.step_action == "RETRY_SAME_STEP"
                manager.rejoin_quorum_for_recovery(
                    plan, error, position if retry else None
                )
                if manager.current_step() > plan.state_step:
                    # 缺席期间的提交属于健康组，不补做优化器更新或发布旧指标。
                    return StepOutcome("HEALED_FORWARD", manager.current_step())
                if retry:
                    continue
                if plan.step_action == "CONTINUE_NEXT_STEP":
                    outcome = "HEALED_FORWARD"
            else:
                # 决议、冻结或发布失败后禁止重做本步。
                manager.commit()
            break
        committed = manager.current_step()
        if committed != step + 1:
            raise RestartRequiredError("L0 step returned without committed progress")
        try:
            on_commit(committed)
        except Exception:
            logger.exception("L0 metric publication failed at step %d", committed)
        return StepOutcome(outcome, committed)
