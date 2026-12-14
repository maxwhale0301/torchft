# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""使用本机单调时钟限制恢复总时间，跨进程仅交换已消耗的相对时间。"""

from __future__ import annotations

from datetime import timedelta
from time import monotonic

from .exceptions import RestartRequiredError


class RecoveryBudget:
    def __init__(
        self, elapsed: float = 0.0, *, bootstrap: timedelta | None = None
    ) -> None:
        self.origin = monotonic() - elapsed
        # 首次同步没有故障 T0，单独使用普通会合超时。
        self.limit = 30.0 if bootstrap is None else bootstrap.total_seconds()
        self.deadline = self.origin + (15 if bootstrap is None else self.limit)
        self.phase = "rendezvous" if bootstrap is None else "bootstrap"

    def tighten(self, elapsed_ms: int) -> None:
        self.origin = min(self.origin, monotonic() - elapsed_ms / 1000)
        self.deadline = min(self.deadline, self.origin + 15)
        self.remaining()

    @property
    def elapsed_ms(self) -> int:
        return int((monotonic() - self.origin) * 1000)

    def start(self, phase: str, seconds: float) -> None:
        self.remaining()
        self.phase = phase
        self.deadline = min(self.origin + self.limit, monotonic() + seconds)
        self.remaining()

    def remaining(self) -> float:
        value = self.deadline - monotonic()
        if value <= 0:
            raise RestartRequiredError(f"L0 {self.phase} deadline exceeded")
        return value

    def timeout(self) -> timedelta:
        return timedelta(seconds=self.remaining())
