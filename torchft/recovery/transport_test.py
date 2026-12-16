# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""在进程内传递 PGTransport 的实际字节流，验证清单、切片和误写边界。"""

from collections import deque
from dataclasses import replace
from datetime import timedelta
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.distributed.tensor import DTensor, Shard
from torchft.checkpointing.pg_transport import PGTransport
from torchft.recovery import DataPosition, RecoveryState, RestartRequiredError
from torchft.recovery.budget import RecoveryBudget
from torchft.recovery.protocols import SnapshotMetadata
from torchft.recovery.transport import _block_checks, _shards, RecoveryTransport


CPU = torch.device("cpu")
META = SnapshotMetadata("job", 3, 7, "step7", "cert7", "replica0", 1, 2, 8, 2)


def state(tensor, lr=0.25):
    return RecoveryState(
        1,
        7,
        {"committed_step": 7},
        {"step": 7, "batches_committed": 14},
        {"weight": tensor, "alias": tensor},
        {"moment": torch.ones(2)},
        {"lr": lr},
        DataPosition(1, 7, 0, "cross_replica_logical"),
        {},
    )


@pytest.fixture
def channel():
    queue = deque()
    pg = MagicMock()

    def send(tensors, rank, tag):
        assert rank == 1
        queue.append((tag, tensors[0].clone()))
        return MagicMock()

    def receive(tensors, rank, tag):
        assert rank == 0
        expected_tag, payload = queue.popleft()
        assert expected_tag == tag
        tensors[0].copy_(payload)
        return MagicMock()

    pg.send.side_effect = send
    pg.recv.side_effect = receive
    return RecoveryTransport(pg, CPU), queue


def test_chunk_boundaries_keep_flat_storage_neighbours_and_aliases(
    channel, monkeypatch
):
    limit = 1024 * 1024
    monkeypatch.setenv("TORCHFT_RECV_CHUNK_BYTES", str(limit))
    transport, packets = channel
    source = torch.full((2 * limit + 11,), 41, dtype=torch.uint8)
    target = torch.full_like(source, 9)
    target_state = state(target[2:-2], 0.5)
    target_state.optimizer["moment"].zero_()
    budget = RecoveryBudget()
    transport.send_state([1], META, state(source[2:-2]), budget)
    # 2 个整块、尾部 7 字节及一个 2 元素 float32 动量，别名不重复发送。
    assert [v.numel() for tag, v in packets if tag >= 3] == [limit, limit, 7, 8]
    with patch.object(
        transport, "_channel", wraps=transport._channel
    ) as channel_factory:
        result = transport.receive_state(0, META, target_state, budget)
    # 写回必须落在原分配的 storage 上。只比较 data_ptr 不能发现分片另建的存储标记。
    _, live = channel_factory.call_args.args
    assert len(live) == 4
    for i, chunk in enumerate(live[:3]):
        assert chunk.untyped_storage() is target.untyped_storage()
        assert chunk.storage_offset() == 2 + i * limit
        assert chunk.numel() == (limit if i < 2 else 7)
    assert not packets
    assert (
        result.model["weight"] is target_state.model["weight"] is result.model["alias"]
    )
    assert torch.equal(target[2:-2], source[2:-2])
    assert target[[0, 1, -2, -1]].tolist() == [9, 9, 9, 9]
    assert result.scheduler["lr"] == 0.25
    assert torch.equal(result.optimizer["moment"], torch.ones(2))


@pytest.mark.parametrize("fault", ["epoch", "rank", "layout", "alias", "payload"])
def test_recovery_refuses_wrong_identity_layout_or_corrupt_payload(channel, fault):
    transport, packets = channel
    source, target = torch.arange(4), torch.full((4,), -1)
    incoming = state(target)
    budget = RecoveryBudget()
    transport.send_state([1], META, state(source), budget)
    expected = META
    if fault == "epoch":
        expected = replace(META, attempt_epoch=6)
    if fault == "rank":
        expected = replace(META, group_rank=0)
    if fault == "layout":
        incoming = state(target.view(2, 2))
    if fault == "alias":
        incoming.model["alias"] = target.clone()
    if fault == "payload":
        next(v for tag, v in packets if tag == 3)[0] ^= 1
    with pytest.raises(
        ValueError, match="checksum" if fault == "payload" else "layout"
    ):
        transport.receive_state(0, expected, incoming, budget)
    if fault != "payload":
        assert target.tolist() == [-1] * 4


def test_equal_shape_on_wrong_mesh_coordinate_is_not_a_recovery_target(channel):
    transport, _ = channel

    def shard(local, coordinate):
        tensor = MagicMock(spec=DTensor)
        tensor.to_local.return_value = local
        tensor.shape = torch.Size([16])
        tensor.placements = (Shard(0), Shard(0))
        tensor.device_mesh.shape = (2, 2)
        tensor.device_mesh.mesh_dim_names = ("dp_shard", "tp")
        tensor.device_mesh.get_coordinate.return_value = coordinate
        return state(tensor)

    target = torch.full((4,), -1)
    budget = RecoveryBudget()
    transport.send_state([1], META, shard(torch.arange(4), [0, 1]), budget)
    with pytest.raises(ValueError, match="layout"):
        transport.receive_state(0, META, shard(target, [1, 0]), budget)
    assert target.tolist() == [-1] * 4
    with pytest.raises(ValueError, match="outside recovery shard mesh"):
        _shards(shard(target, None), CPU)


def test_reject_partially_overlapping_and_noncontiguous_targets():
    tensor = torch.zeros(8)
    partial = state(tensor[:6])
    partial.model["alias"] = tensor[3:]
    with pytest.raises(ValueError, match="overlapping"):
        _shards(partial, CPU)
    with pytest.raises(ValueError, match="non-contiguous"):
        _shards(state(tensor[::2]), CPU)


def test_device_block_checks_bound_int32_and_distinguish_permutations():
    weights = torch.arange(1, 4097, dtype=torch.int32)
    data = torch.full((4096 + 2,), 255, dtype=torch.uint8)
    sums = torch.cat(_block_checks(data, weights))
    assert sums.tolist() == [4096 * 255, 4096 * 4097 // 2 * 255, 510, 765]
    data[0] = 3
    before = torch.cat(_block_checks(data, weights))
    data[0], data[1] = 255, 3
    after = torch.cat(_block_checks(data, weights))
    assert before[0] == after[0] and before[1] != after[1]


def test_deadline_is_recomputed_before_each_wait_and_false_is_failure(channel):
    transport, _ = channel
    budget = RecoveryBudget()
    budget.start("transfer", 1)
    work = MagicMock()
    work.wait.return_value = False
    with pytest.raises(TimeoutError, match="did not complete"):
        transport._channel(budget)._wait(work, timedelta(seconds=10))
    assert timedelta() < work.wait.call_args.args[0] <= timedelta(seconds=1)
    with pytest.raises(RestartRequiredError, match="transfer"):
        budget.start("transfer", 0)


@pytest.mark.parametrize("failure", ["post", "wait", "copy", "expired"])
def test_recovery_drains_posted_chunks_within_original_budget(
    channel, monkeypatch, failure
):
    transport, _ = channel
    limit = 1024 * 1024
    monkeypatch.setenv("TORCHFT_RECV_CHUNK_BYTES", str(limit))
    # 每块两个张量。第一块失败时只允许收尾已投递的工作，不得写入下一块或下发第三块。
    source = [torch.ones(limit // 2, dtype=torch.uint8) for _ in range(6)]
    target = [torch.zeros_like(tensor) for tensor in source]
    transport._channel(RecoveryBudget()).send_checkpoint([1], 7, source)
    recv = transport._pg.recv.side_effect
    now = [0.0]
    posted, waited = [], []

    def post(tensors, rank, tag):
        if failure == "post" and tag == 6:
            raise RuntimeError("first post error")
        work = recv(tensors, rank, tag)
        if tag < 3:
            return work
        posted.append(tag)

        def wait(timeout):
            waited.append((tag, timeout))
            now[0] += 0.125
            if tag == 3 and failure in ("wait", "expired"):
                if failure == "expired":
                    now[0] = 1.0
                raise RuntimeError("first wait error")
            if tag == 5:
                raise RuntimeError("secondary error during cleanup")
            return True

        work.wait.side_effect = wait
        return work

    transport._pg.recv.side_effect = post
    if failure == "copy":
        monkeypatch.setattr(
            target[0], "copy_", MagicMock(side_effect=RuntimeError("first copy error"))
        )
    with patch("torchft.recovery.budget.monotonic", side_effect=lambda: now[0]):
        budget = RecoveryBudget()
        budget.start("transfer", 1)
        with pytest.raises(RuntimeError, match="first .* error"):
            transport._channel(budget, target).recv_checkpoint(0, "", 7)
    assert posted == ([3, 4, 5] if failure == "post" else [3, 4, 5, 6])
    expected = [3] if failure == "expired" else posted
    assert waited == [
        (tag, timedelta(seconds=1 - index * 0.125))
        for index, tag in enumerate(expected)
    ]
    assert all(not tensor.any() for tensor in target)


def test_recovery_send_preserves_first_error_and_drains_batch(channel):
    transport, _ = channel
    works = [MagicMock() for _ in range(3)]
    transport._pg.send.side_effect = works
    works[0].wait.return_value = False
    works[1].wait.side_effect = RuntimeError("secondary error")
    with pytest.raises(TimeoutError, match="did not complete"):
        transport._channel(RecoveryBudget()).send_checkpoint([1], 7, [torch.ones(1)])
    assert [work.wait.call_count for work in works] == [1, 1, 1]


def test_submillisecond_recovery_budget_never_becomes_an_unbounded_wait(channel):
    transport, _ = channel
    work = MagicMock()
    with patch("torchft.recovery.budget.monotonic", return_value=0.0):
        budget = RecoveryBudget()
        budget.start("transfer", 0.0005)
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            transport._channel(budget)._wait(work, timedelta(seconds=10))
    work.wait.assert_not_called()


@pytest.mark.parametrize("shared", [False, True])
def test_chunk_override_receives_only_current_work_list(channel, monkeypatch, shared):
    transport, _ = channel
    limit = 1024 * 1024
    monkeypatch.setenv("TORCHFT_RECV_CHUNK_BYTES", str(limit))
    source = [torch.full((limit,), k, dtype=torch.uint8) for k in range(3)]
    seen = []

    class Override(PGTransport):
        def _drain_chunk(
            self, works, chunk, bufs, results, paths, live_leaves, timeout
        ):
            # 下游覆盖该方法时只等待当前块，且可用原参数名调用父类。
            assert isinstance(works, list)
            assert len(works) == len(chunk) == len(bufs) == 1
            seen.extend(works)
            super()._drain_chunk(
                works=works,
                chunk=chunk,
                bufs=bufs,
                results=results,
                paths=paths,
                live_leaves=live_leaves,
                timeout=timeout,
            )

    transport.send_checkpoint([1], 7, source)
    receiver = Override(
        pg=transport._pg,
        timeout=timedelta(seconds=5),
        device=CPU,
        remaining_timeout=RecoveryBudget().timeout if shared else None,
    )
    result = receiver.recv_checkpoint(0, "", 7)
    assert len(seen) == 3 and all(work.wait.call_count == 1 for work in seen)
    assert all(torch.equal(a, b) for a, b in zip(result, source, strict=True))


def test_channel_without_recovery_budget_keeps_original_wait_contract(channel):
    transport, _ = channel
    works = [MagicMock() for _ in range(3)]
    transport._pg.send.side_effect = works
    works[0].wait.side_effect = RuntimeError("first error")
    # 没有 L0 剩余预算时保留调用者显式传入的零超时，失败后不能追加等待。
    with pytest.raises(RuntimeError, match="first error"):
        transport.send_checkpoint([1], 7, [torch.ones(1)], timedelta(0))
    works[0].wait.assert_called_once_with(timedelta(0))
    assert all(not work.wait.called for work in works[1:])
