# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""调用者收到 RestartRequiredError 后必须结束本次进程内恢复。"""


class RestartRequiredError(RuntimeError):
    """当前作业代次不能安全地继续训练。"""


class TorchFTCommitTimeoutError(TimeoutError):
    """授权回复缺失，必须使用原轮身份查证。"""


class VoteRejected(RuntimeError):
    """Lighthouse 已关闭本轮投票。"""


class DirtyStateError(RuntimeError):
    """应用明确报告本地持久状态失效，必须从已发布的副本修复。"""
