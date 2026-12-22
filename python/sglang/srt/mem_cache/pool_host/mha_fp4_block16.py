# SPDX-License-Identifier: Apache-2.0
"""HiCache host (L2) pool for the fp4_e4m3_block16 MHA KV cache.

The block-scaled FP4 KV pool keeps, per layer and direction, two uint8 tensors:
  * the packed fp4 payload ``(tokens, head_num, head_dim // 2)``;
  * block-16 scales ``(tokens, head_num, head_dim // 16)``, reported as
    ``KVScaleBuffers`` with the per-token ``KVScaleLayout.TOKEN`` layout.

``MHATokenToKVPoolHost`` interprets the payload with ``head_dim`` in logical
elements and rejects the TOKEN scale layout. This subclass feeds the stock
host pool a packed-geometry view of the payload (``head_dim // 2``) and keeps
the K/V scale rows in two extra pinned host buffers, moved per page with the
copy-engine range helper (the same primitive the MiniMax NVFP4 host pool uses
for its opaque page rows).

Only host-memory (L2) caching is supported; the L3 storage hooks refuse.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from sglang.srt.mem_cache.device_pool_info import (
    KVBufferLayout,
    KVScaleLayout,
    MHABufferInfo,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    _cuda_host_unregister,
)
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.utils import is_cuda, is_hip

_is_cuda = is_cuda()
_is_hip = is_hip()
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import transfer_embedding_ranges_direct

FP4_BLOCK16_SCALE_BLOCK = 16
_DIRECT_BATCH_ENTRIES = 4096


def is_fp4_block16_token_scales(buffer_info: MHABufferInfo) -> bool:
    """Whether ``buffer_info`` is a packed-fp4 payload with TOKEN block-16 scales."""
    scales = buffer_info.scales
    if scales is None or scales.layout != KVScaleLayout.TOKEN:
        return False
    if buffer_info.dtype != torch.uint8:
        return False
    if buffer_info.buffers.layout != KVBufferLayout.NHD:
        return False
    if not scales.k or not scales.v or not buffer_info.buffers.k:
        return False
    k_buf = buffer_info.buffers.k[0]
    k_sf = scales.k[0]
    return (
        k_buf.dim() == 3
        and k_sf.dim() == 3
        and k_buf.shape[0] == k_sf.shape[0]
        and k_buf.shape[-1] * 2 == buffer_info.head_dim
        and k_sf.shape[-1] * FP4_BLOCK16_SCALE_BLOCK == buffer_info.head_dim
    )


def _merge_ranges(src_rows: np.ndarray, dst_rows: np.ndarray):
    """Coalesce row pairs that are consecutive on both sides into runs."""
    if src_rows.size == 0:
        return [], [], []
    breaks = np.flatnonzero((np.diff(src_rows) != 1) | (np.diff(dst_rows) != 1)) + 1
    starts = np.concatenate(([0], breaks))
    lengths = np.diff(np.concatenate((starts, [src_rows.size])))
    return src_rows[starts].tolist(), dst_rows[starts].tolist(), lengths.tolist()


def _packed_info(info: MHABufferInfo) -> MHABufferInfo:
    """Payload view with the packed fp4 width and no scale description."""
    if not is_fp4_block16_token_scales(info):
        raise NotImplementedError(
            "fp4 block-16 HiCache host pool received an incompatible buffer info "
            f"(dtype={info.dtype}, head_dim={info.head_dim}, "
            f"scales={None if info.scales is None else info.scales.layout})"
        )
    return MHABufferInfo(
        buffers=info.buffers,
        page_size=info.page_size,
        head_num=info.head_num,
        head_dim=info.head_dim // 2,
        v_head_dim=info.v_head_dim // 2,
        dtype=info.dtype,
        device=info.device,
        scales=None,
        page_envelope=info.page_envelope,
        transfer_buffers=info.transfer_buffers,
    )


class MHATokenToKVPoolFP4Block16Host(MHATokenToKVPoolHost):
    """fp4_e4m3_block16 MHA KV host pool: packed payload + TOKEN scale rows."""

    def __init__(
        self,
        buffer_info: MHABufferInfo,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        draft_buffer_infos: Sequence[MHABufferInfo] = (),
        write_back_staging: torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | None = None,
        pool_label: str = "kv",
        head_group_num: int = 1,
        page_unified_layout=None,
        host_token_capacity: int | None = None,
        io_backend: str = "kernel",
    ):
        if layout not in ("page_first", "page_first_direct", "layer_first"):
            raise NotImplementedError(
                "fp4 block-16 KV HiCache supports page_first, "
                f"page_first_direct and layer_first layouts, got {layout!r}"
            )
        if page_unified_layout is not None:
            raise NotImplementedError(
                "fp4 block-16 KV HiCache does not implement the page_unified layout"
            )

        k_scales = tuple(buffer_info.scales.k)
        v_scales = tuple(buffer_info.scales.v)
        packed_drafts = []
        for draft_info in draft_buffer_infos:
            if draft_info.scales is None:
                raise NotImplementedError(
                    "fp4 block-16 KV HiCache cannot pack a draft KV pool without "
                    "per-token scales"
                )
            k_scales += tuple(draft_info.scales.k)
            v_scales += tuple(draft_info.scales.v)
            packed_drafts.append(_packed_info(draft_info))

        # Scale row geometry (bytes per (token, layer)), from the original info.
        self._k_scale_row = buffer_info.head_num * (
            buffer_info.head_dim // FP4_BLOCK16_SCALE_BLOCK
        )
        self._v_scale_row = buffer_info.head_num * (
            buffer_info.v_head_dim // FP4_BLOCK16_SCALE_BLOCK
        )
        self._k_scale_page_bytes = self._k_scale_row * page_size
        self._v_scale_page_bytes = self._v_scale_row * page_size
        self._scale_k_device = k_scales
        self._scale_v_device = v_scales
        self.k_scale_host: torch.Tensor | None = None
        self.v_scale_host: torch.Tensor | None = None
        self._k_scale_dev_rows: list[torch.Tensor] = []
        self._v_scale_dev_rows: list[torch.Tensor] = []

        packed = _packed_info(buffer_info)
        super().__init__(
            packed,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            pin_memory,
            device,
            allocator_type,
            device_capacity_tokens=device_capacity_tokens,
            start_layer=start_layer,
            end_layer=end_layer,
            draft_buffer_infos=packed_drafts,
            write_back_staging=write_back_staging,
            pool_label=pool_label,
            head_group_num=head_group_num,
            page_unified_layout=None,
            host_token_capacity=host_token_capacity,
            io_backend=io_backend,
        )
        if (
            len(self._scale_k_device) != self.layer_num
            or len(self._scale_v_device) != self.layer_num
        ):
            raise ValueError(
                "fp4 block-16 KV HiCache: scale layer count mismatch "
                f"(k={len(self._scale_k_device)}, v={len(self._scale_v_device)}, "
                f"layers={self.layer_num})"
            )
        self._init_scale_hosts()

    # ----- scale host mirrors -------------------------------------------------

    def _init_scale_hosts(self) -> None:
        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        self.k_scale_host = alloc_func(
            (self.layer_num, self.page_num, self._k_scale_page_bytes),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )
        self.v_scale_host = alloc_func(
            (self.layer_num, self.page_num, self._v_scale_page_bytes),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )

        def rows_of(tensors, page_bytes):
            rows = []
            for tensor in tensors:
                if not tensor.is_contiguous():
                    raise ValueError(
                        "fp4 block-16 KV HiCache: device scale tensors must be "
                        "contiguous for page-row transfers"
                    )
                flat = tensor.reshape(-1)
                if flat.numel() % page_bytes:
                    raise ValueError(
                        "fp4 block-16 KV HiCache: device scale tensor shape "
                        f"{tuple(tensor.shape)} is not whole "
                        f"{self.page_size}-token pages of {page_bytes} bytes"
                    )
                rows.append(flat.view(-1, page_bytes))
            return rows

        self._k_scale_dev_rows = rows_of(self._scale_k_device, self._k_scale_page_bytes)
        self._v_scale_dev_rows = rows_of(self._scale_v_device, self._v_scale_page_bytes)

    def get_size_per_token(self):
        payload = MHATokenToKVPoolHost.get_size_per_token(self)
        scales = (self._k_scale_row + self._v_scale_row) * self.layer_num
        return payload + scales

    def get_mapping_lengths(self) -> list[int]:
        return [
            self.size * MHATokenToKVPoolHost.get_size_per_token(self),
            self.layer_num * self.page_num * self._k_scale_page_bytes,
            self.layer_num * self.page_num * self._v_scale_page_bytes,
        ]

    # ----- scale transfers ----------------------------------------------------

    def _page_ids(self, indices: torch.Tensor) -> np.ndarray:
        pages = indices[:: self.page_size] // self.page_size
        return pages.to("cpu").numpy().astype(np.int64)

    def _dma_rows(self, src, dst, src_starts, dst_starts, lengths) -> None:
        if not lengths:
            return
        if src.is_cuda and dst.is_cuda:
            raise ValueError("fp4 block-16 KV HiCache: DMA expects one host side")
        for i in range(0, len(lengths), _DIRECT_BATCH_ENTRIES):
            end = i + _DIRECT_BATCH_ENTRIES
            transfer_embedding_ranges_direct(
                src, dst, src_starts[i:end], dst_starts[i:end], lengths[i:end]
            )

    def _torch_rows(self, src, dst, src_rows, dst_rows) -> None:
        if src_rows.size == 0:
            return
        idx_src = torch.from_numpy(src_rows).to(src.device)
        idx_dst = torch.from_numpy(dst_rows).to(dst.device)
        dst.index_copy_(0, idx_dst, src.index_select(0, idx_src).to(dst.device))

    def _backup_scales(self, host_indices, device_indices) -> None:
        if host_indices.numel() == 0:
            return
        host_pages = self._page_ids(host_indices)
        dev_pages = self._page_ids(device_indices)
        src_starts, dst_starts, lengths = _merge_ranges(dev_pages, host_pages)
        for layer in range(self.layer_num):
            for host_buf, dev_rows in (
                (self.k_scale_host, self._k_scale_dev_rows),
                (self.v_scale_host, self._v_scale_dev_rows),
            ):
                src = dev_rows[layer]
                dst = host_buf[layer]
                if src.is_cuda:
                    self._dma_rows(src, dst, src_starts, dst_starts, lengths)
                else:
                    self._torch_rows(src, dst, dev_pages, host_pages)

    def _load_scales(self, layer_id: int, host_indices, device_indices) -> None:
        if host_indices.numel() == 0:
            return
        host_pages = self._page_ids(host_indices)
        dev_pages = self._page_ids(device_indices)
        src_starts, dst_starts, lengths = _merge_ranges(host_pages, dev_pages)
        for host_buf, dev_rows in (
            (self.k_scale_host, self._k_scale_dev_rows),
            (self.v_scale_host, self._v_scale_dev_rows),
        ):
            src = host_buf[layer_id]
            dst = dev_rows[layer_id]
            if dst.is_cuda:
                self._dma_rows(src, dst, src_starts, dst_starts, lengths)
            else:
                self._torch_rows(src, dst, host_pages, dev_pages)

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        super().backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )
        self._backup_scales(host_indices, device_indices)

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        super().load_to_device_per_layer(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )
        if not is_draft and not 0 <= layer_id < self.target_layer_num:
            return
        if 0 <= layer_id < self.layer_num:
            self._load_scales(layer_id, host_indices, device_indices)

    # ----- lifecycle / storage hooks -----------------------------------------

    def get_hybrid_pool_buffer(self):
        return [self.k_buffer, self.v_buffer, self.k_scale_host, self.v_scale_host]

    def destroy(self):
        super().destroy()
        if getattr(self, "k_scale_host", None) is not None:
            for buf in (self.k_scale_host, self.v_scale_host):
                if buf is not None and self.pin_memory and (_is_cuda or _is_hip):
                    _cuda_host_unregister(buf)
            self.k_scale_host = None
            self.v_scale_host = None

    def _no_l3(self, what: str):
        raise NotImplementedError(
            "fp4 block-16 KV HiCache host pool supports only L2 (host memory) "
            f"caching; L3 storage hook {what} is not implemented."
        )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        self._no_l3("get_data_page")

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        self._no_l3("get_dummy_flat_data_page")

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        self._no_l3("set_from_flat_data_page")

    def get_page_buffer_meta(self, indices):
        self._no_l3("get_page_buffer_meta")

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return False
