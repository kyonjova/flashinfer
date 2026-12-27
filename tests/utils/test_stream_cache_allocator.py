"""Tests that FlashInfer cache buffers honor active persistent_constant_allocator scopes."""

from __future__ import annotations

import pytest
import torch

from flashinfer._device_constants import persistent_constant_allocator
from flashinfer.utils import (
    _cache_buf,
    _cache_buf_retired,
    _get_cache_buf,
    _get_stream_cache_buf,
    _stream_cache_buf,
)


def _recording_cpu_allocator(
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]],
):
    def _alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        calls.append((shape, dtype, device))
        return torch.full(shape, 7, dtype=dtype, device=device)

    return _alloc


def test_stream_cache_buf_honors_persistent_constant_allocator_and_isolates_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active persistent_constant_allocator routes _get_stream_cache_buf without MemPool escape."""

    def _forbidden_mem_pool(*_args, **_kwargs):
        raise AssertionError(
            "bare torch.cuda.MemPool() must not be created inside scoped allocator"
        )

    monkeypatch.setattr(torch.cuda, "MemPool", _forbidden_mem_pool)

    calls_a: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    calls_b: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    retired_before = len(_cache_buf_retired)
    stream_keys_before = set(_stream_cache_buf.keys())

    with persistent_constant_allocator(_recording_cpu_allocator(calls_a)) as scope_a:
        buf_a1 = _get_stream_cache_buf(
            "test_ws", 64, torch.device("cpu"), zero_init=True
        )
        assert buf_a1.shape == (64,)
        assert int(buf_a1.sum().item()) == 0
        assert len(calls_a) == 1

        # Reuse without reallocating when num_bytes <= cached capacity.
        buf_a1_reuse = _get_stream_cache_buf("test_ws", 32, torch.device("cpu"))
        assert buf_a1_reuse is buf_a1
        assert len(calls_a) == 1

        # Growing retires the prior buffer into the active scope rather than process globals.
        buf_a2 = _get_stream_cache_buf(
            "test_ws", 128, torch.device("cpu"), zero_init=False
        )
        assert buf_a2.shape == (128,)
        assert buf_a2 is not buf_a1
        assert int(buf_a2[0].item()) == 7
        assert len(calls_a) == 2
        assert scope_a.lookup(("_stream_cache_buf", "__retired__")) == [buf_a1]

    # A separate export scope must not share buffers with scope_a or pollute process globals.
    with persistent_constant_allocator(_recording_cpu_allocator(calls_b)):
        buf_b = _get_stream_cache_buf(
            "test_ws", 64, torch.device("cpu"), zero_init=True
        )
        assert buf_b is not buf_a1
        assert buf_b is not buf_a2
        assert len(calls_b) == 1

    assert len(_cache_buf_retired) == retired_before
    assert set(_stream_cache_buf.keys()) == stream_keys_before


def test_cache_buf_honors_persistent_constant_allocator() -> None:
    """Active persistent_constant_allocator routes _get_cache_buf into the bound scope."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    global_keys_before = set(_cache_buf.keys())

    with persistent_constant_allocator(_recording_cpu_allocator(calls)):
        buf1 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        buf2 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        assert buf1 is buf2
        assert int(buf1.sum().item()) == 0
        assert len(calls) == 1

    assert set(_cache_buf.keys()) == global_keys_before


def test_stream_cache_buf_raises_if_uninitialized_during_cuda_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allocating a new scoped buffer during CUDA graph capture fails fast instead of escaping."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda _idx: 12345)

    with (
        persistent_constant_allocator(_recording_cpu_allocator(calls)),
        pytest.raises(RuntimeError, match="not initialized for CUDA graph capture"),
    ):
        _get_stream_cache_buf("uncaptured_ws", 64, torch.device("cuda", 0))
    assert calls == []
