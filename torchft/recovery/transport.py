# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""恢复窗口内只传逻辑分片。PGTransport 负责收发、分块和 live copy。"""

from __future__ import annotations

import hashlib
import logging
import pickle
from datetime import timedelta
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten_with_path, tree_unflatten
from torchft.checkpointing.pg_transport import PGTransport
from torchft.process_group import ProcessGroup

from .budget import RecoveryBudget
from .protocols import RecoveryState, SnapshotMetadata


logger = logging.getLogger(__name__)


def _shards(
    state: RecoveryState, device: torch.device, *, for_receive: bool = False
) -> tuple:
    """仅传连续而互不重叠的视图。完全相同的别名共用同一份载荷。"""
    items, spec = tree_flatten_with_path(state)
    layout: list[tuple] = []
    scalars = []
    views: list[torch.Tensor] = []
    storages: dict[tuple, int] = {}
    regions: dict[int, set[tuple[int, int]]] = {}
    limit = PGTransport._recv_chunk_bytes()
    for path, leaf in items:
        if not isinstance(leaf, torch.Tensor):
            scalars.append(leaf)
            layout.append((path, type(leaf)))
            continue
        scalars.append(None)
        placement = None
        local = leaf
        if isinstance(leaf, DTensor):
            coordinate = leaf.device_mesh.get_coordinate()
            if coordinate is None:
                raise ValueError(f"rank outside recovery shard mesh {path}")
            placement = (
                leaf.shape,
                leaf.device_mesh.shape,
                leaf.device_mesh.mesh_dim_names,
                tuple(coordinate),
                leaf.placements,
            )
            local = leaf.to_local()
        if (
            local.layout != torch.strided
            or not local.is_contiguous()
            or local.is_conj()
            or local.is_neg()
        ):
            raise ValueError(f"unsupported non-contiguous recovery shard {path}")
        if local.device.type != "cpu" and (
            local.device.type != device.type
            or (device.index is not None and local.device.index != device.index)
        ):
            raise ValueError(f"unexpected shard device {path}")
        storage = local.untyped_storage()
        storage_id = storages.setdefault(
            (local.device, storage.data_ptr()), len(storages)
        )
        start = int(local.storage_offset()) * local.element_size()
        stop = start + int(local.nbytes)
        layout.append(
            (
                path,
                local.device.type,
                local.dtype,
                local.shape,
                local.stride(),
                storage_id,
                storage.nbytes(),
                start,
                stop,
                placement,
            )
        )
        seen = regions.setdefault(storage_id, set())
        if start == stop or (start, stop) in seen:
            continue
        if start < 0 or stop > storage.nbytes():
            raise ValueError(f"out-of-bounds recovery shard {path}")
        seen.add((start, stop))
        for offset in range(start, stop, limit):
            end = min(stop, offset + limit)
            view = torch.empty(0, dtype=torch.uint8, device=local.device)
            if for_receive:
                # 接收端用 copy_ 写回。切片 storage 会另建分配标记，原存储仍可能是 unsafe。
                # 用字节偏移保留原存储，完整覆盖仍由 UCE 后端独立检查。
                view.set_(storage, offset, (end - offset,), (1,))
            else:
                # 发送端按整个 storage 发包，每块只暴露本区间，避免带上相邻参数。
                region = (
                    storage
                    if offset == 0 and end == storage.nbytes()
                    else storage[offset:end]
                )
                view.set_(region)
            if (
                view.data_ptr() != storage.data_ptr() + offset
                or view.nbytes != end - offset
            ):
                raise ValueError(f"backend cannot alias recovery shard {path}")
            views.append(view)
    for ranges in regions.values():
        ordered = sorted(ranges)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("partially overlapping recovery views")
    return (spec, layout, limit), scalars, views


def _block_checks(view: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
    # 加权和可检出块内两个不同字节互换。255 * (1 + ... + 4096) 小于 int32 上限。
    # 分窗计算，避免把整个 1 GiB 收发块转成 int32。
    checks = []
    for window in view.split(8 * 1024 * 1024):
        count = window.numel() // weights.numel() * weights.numel()
        if count:
            rows = window[:count].view(-1, weights.numel()).int()
            checks.append(rows.sum(1, dtype=torch.int32))
            checks.append(rows.mul_(weights).sum(1, dtype=torch.int32))
        if count < window.numel():
            tail = window[count:].int()
            checks.append(tail.sum(dtype=torch.int32).reshape(1))
            checks.append(
                tail.mul_(weights[: tail.numel()]).sum(dtype=torch.int32).reshape(1)
            )
    return checks


def _digest(views: list[torch.Tensor]) -> bytes:
    """主机分片直接哈希。设备分片仅回传每块的整数校验值。"""
    digest = hashlib.sha256()
    checks = []
    weights = None
    for view in views:
        if view.device.type == "cpu":
            digest.update(view.numpy().data)
            continue
        if weights is None:
            weights = torch.arange(1, 4097, device=view.device, dtype=torch.int32)
        checks.extend(_block_checks(view, weights))
    if checks:
        digest.update(torch.cat(checks).cpu().numpy().data)
    return digest.digest()


class RecoveryTransport(PGTransport[Any]):
    """同一重建后的 PG 先发送清单，校验通过后再接收分片。"""

    def __init__(self, pg: ProcessGroup, device: torch.device) -> None:
        super().__init__(pg=pg, device=device, timeout=timedelta(seconds=10))
        self._recv_chunk_bytes()

    def _channel(
        self, budget: RecoveryBudget, live: list[torch.Tensor] | None = None
    ) -> PGTransport[Any]:
        return PGTransport(
            self._pg,
            budget.timeout(),
            self._device,
            state_dict=(lambda: live) if live is not None else None,
            chunked_live_recv=True,
            remaining_timeout=budget.timeout,
        )

    @torch.no_grad()
    def send_state(
        self,
        destinations: list[int],
        metadata: SnapshotMetadata,
        state: RecoveryState,
        budget: RecoveryBudget,
    ) -> None:
        step = metadata.committed_step
        state.validate(step)
        layout, scalars, views = _shards(state, self._device)
        header = pickle.dumps((metadata, layout, scalars, _digest(views)))
        channel = self._channel(budget)
        channel.send_checkpoint(
            destinations, step, (header, hashlib.sha256(header).digest())
        )
        channel.send_checkpoint(destinations, step, views, budget.timeout())
        logger.info(
            "L0 sent step=%d group_rank=%d bytes=%d views=%d",
            step,
            metadata.group_rank,
            sum(view.nbytes for view in views),
            len(views),
        )

    @torch.no_grad()
    def receive_state(
        self,
        source: int,
        expected: SnapshotMetadata,
        target: RecoveryState,
        budget: RecoveryBudget,
    ) -> RecoveryState:
        step = expected.committed_step
        layout, _, views = _shards(target, self._device, for_receive=True)
        header, checksum = self._channel(budget).recv_checkpoint(source, "", step)
        if hashlib.sha256(header).digest() != checksum:
            raise ValueError("recovery manifest checksum mismatch")
        metadata, remote_layout, scalars, payload_checksum = pickle.loads(header)
        if metadata != expected or layout != remote_layout:
            raise ValueError("recovery identity or shard layout mismatch")
        items, spec = tree_flatten_with_path(target)
        leaves = [
            value if isinstance(value, torch.Tensor) else scalar
            for (_, value), scalar in zip(items, scalars, strict=True)
        ]
        state = tree_unflatten(leaves, spec)
        state.validate(step)
        received = self._channel(budget, views).recv_checkpoint(source, "", step)
        if len(received) != len(views) or any(
            a is not b for a, b in zip(received, views, strict=True)
        ):
            raise ValueError("recovery did not populate all live shards")
        if _digest(views) != payload_checksum:
            raise ValueError("recovery payload checksum mismatch")
        logger.info(
            "L0 received step=%d group_rank=%d bytes=%d views=%d",
            step,
            expected.group_rank,
            sum(view.nbytes for view in views),
            len(views),
        )
        return state
