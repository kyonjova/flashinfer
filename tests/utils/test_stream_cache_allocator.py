"""Tests that FlashInfer cache buffers honor active persistent_constant_allocator scopes."""

from __future__ import annotations

import pytest
import torch

from flashinfer._device_constants import (
    device_constant_snapshot,
    persistent_constant_allocator,
)
from flashinfer.utils import (
    _cache_buf,
    _cache_buf_retired,
    _get_cache_alibi_slopes_buf,
    _get_cache_buf,
    _get_stream_cache_buf,
    _stream_cache_buf,
    _stream_cache_mem_pools,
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

    real_mem_pool = torch.cuda.MemPool

    class _ForbiddenMemPool(real_mem_pool):
        def __new__(cls, *_args, **_kwargs):
            raise AssertionError(
                "bare torch.cuda.MemPool() must not be created inside scoped allocator"
            )

    monkeypatch.setattr(torch.cuda, "MemPool", _ForbiddenMemPool)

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

        # Growing retires the prior buffer privately without polluting constant snapshot/len.
        buf_a2 = _get_stream_cache_buf(
            "test_ws", 128, torch.device("cpu"), zero_init=False
        )
        assert buf_a2.shape == (128,)
        assert buf_a2 is not buf_a1
        assert int(buf_a2[0].item()) == 7
        assert len(calls_a) == 2
        assert len(scope_a) == 0
        assert device_constant_snapshot(scope=scope_a) == {}
        assert scope_a._retired_scratch == [buf_a1]

        scope_a.clear()
        assert scope_a._scratch_entries == {}
        assert scope_a._retired_scratch == []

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


def test_cache_buf_and_alibi_slopes_honor_persistent_constant_allocator() -> None:
    """Active persistent_constant_allocator routes _get_cache_buf and alibi slopes into scope."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    global_keys_before = set(_cache_buf.keys())

    with persistent_constant_allocator(_recording_cpu_allocator(calls)) as scope:
        buf1 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        buf2 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        assert buf1 is buf2
        assert int(buf1.sum().item()) == 0
        assert len(calls) == 1
        assert len(scope) == 0

        slopes1 = _get_cache_alibi_slopes_buf(8, torch.device("cpu"))
        slopes2 = _get_cache_alibi_slopes_buf(8, torch.device("cpu"))
        assert slopes1 is slopes2
        assert slopes1.shape == (8,)
        assert len(calls) == 2
        assert len(scope) == 1

    assert set(_cache_buf.keys()) == global_keys_before


def test_unscoped_cache_buf_fallback_preserves_legacy_behavior() -> None:
    """Unscoped callers (scope.allocator is None) continue using legacy module-global cache."""
    key_name = "test_unscoped_fallback_ws"
    key = (key_name, torch.device("cpu"))
    try:
        with persistent_constant_allocator(None):
            buf = _get_cache_buf(key_name, 32, torch.device("cpu"), zero_init=True)
            assert _cache_buf[key] is buf
    finally:
        _cache_buf.pop(key, None)


def test_stream_cache_buf_isolates_distinct_streams_and_reuses_same_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct streams (including capture streams) never alias scratch storage."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    stream_state = {"handle": 1001, "capturing": False}

    def _cpu_backing_alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        calls.append((shape, dtype, device))
        return torch.empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: stream_state["capturing"]
    )
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda _idx: stream_state["handle"],
        raising=False,
    )

    with persistent_constant_allocator(_cpu_backing_alloc):
        prewarmed_s1 = _get_stream_cache_buf("capture_ws", 64, torch.device("cuda", 0))
        assert len(calls) == 1

        # Same-stream capture reuses prewarmed buffer without reallocating.
        stream_state["capturing"] = True
        captured_s1 = _get_stream_cache_buf("capture_ws", 64, torch.device("cuda", 0))
        assert captured_s1 is prewarmed_s1
        assert len(calls) == 1

        # Growing on the same stream allocates through the bound persistent allocator.
        grown_s1 = _get_stream_cache_buf("capture_ws", 256, torch.device("cuda", 0))
        assert grown_s1 is not prewarmed_s1
        assert grown_s1.shape == (256,)
        assert len(calls) == 2

        # A distinct capturing stream must allocate its own buffer instead of aliasing s1.
        stream_state["handle"] = 9999
        captured_s2 = _get_stream_cache_buf("capture_ws", 64, torch.device("cuda", 0))
        assert captured_s2 is not prewarmed_s1
        assert captured_s2 is not grown_s1
        assert captured_s2.shape == (64,)
        assert len(calls) == 3


def test_zero_init_scratch_buffer_rejects_unprewarmed_or_growing_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """zero_init=True scratch misses or growth during CUDA graph capture fail fast."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    stream_state = {"capturing": False}

    def _cpu_backing_alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        calls.append((shape, dtype, device))
        return torch.empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: stream_state["capturing"]
    )

    with persistent_constant_allocator(_cpu_backing_alloc) as scope:
        dev = torch.device("cuda", 0)
        prewarmed = scope.get_scratch_buffer(
            "cache", "zero_ws", 64, dev, zero_init=True
        )
        assert len(calls) == 1

        stream_state["capturing"] = True
        reused = scope.get_scratch_buffer("cache", "zero_ws", 64, dev, zero_init=True)
        assert reused is prewarmed
        assert len(calls) == 1

        with pytest.raises(RuntimeError, match="must be prewarmed before CUDA graph capture"):
            scope.get_scratch_buffer("cache", "zero_ws", 128, dev, zero_init=True)
        with pytest.raises(RuntimeError, match="must be prewarmed before CUDA graph capture"):
            scope.get_scratch_buffer("cache", "missing_zero_ws", 64, dev, zero_init=True)
        assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_stream_cache_buf_prewarm_and_cuda_graph_capture_keeps_transient_pool_clean() -> (
    None
):
    """Real CUDA same-stream capture reuses; distinct streams stay isolated with clean transient pool."""
    device = torch.device("cuda", 0)
    persistent_pool = torch.cuda.MemPool()
    transient_pool = torch.cuda.MemPool()
    persistent_backing: list[torch.Tensor] = []
    pools_before = dict(_stream_cache_mem_pools)

    def _persistent_alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        with torch.cuda.use_mem_pool(persistent_pool, device=device):
            t = torch.empty(shape, dtype=dtype, device=device)
        persistent_backing.append(t)
        return t

    with persistent_constant_allocator(_persistent_alloc) as scope:
        with torch.cuda.use_mem_pool(transient_pool, device=device):
            stream_a = torch.cuda.Stream(device=device)
            stream_b = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream_a):
                prewarmed_a = _get_stream_cache_buf("cuda_capture_ws", 1024, device)
            assert len(persistent_backing) == 1

            graph_a = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_a, stream=stream_a):
                during_a = _get_stream_cache_buf("cuda_capture_ws", 1024, device)
                during_a.fill_(3)
                grown_a = _get_stream_cache_buf("cuda_capture_ws", 2048, device)
                grown_a.fill_(5)

            assert during_a is prewarmed_a
            assert grown_a.size(0) == 2048
            assert len(persistent_backing) == 2

            graph_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_b, stream=stream_b):
                during_b = _get_stream_cache_buf("cuda_capture_ws", 1024, device)
                during_b.fill_(9)

            assert during_b is not prewarmed_a
            assert during_b is not grown_a
            assert len(persistent_backing) == 3

            graph_a.replay()
            graph_b.replay()
            torch.cuda.synchronize(device)

        assert _stream_cache_mem_pools == pools_before
        active_transient = [
            blk
            for seg in torch.cuda.memory_snapshot(include_traces=False)
            if seg["device"] == device.index
            and tuple(seg["segment_pool_id"]) == tuple(transient_pool.id)
            for blk in seg["blocks"]
            if blk["state"] != "inactive"
        ]
        assert active_transient == []
        assert len(scope) == 0

        del transient_pool
        torch.cuda.empty_cache()
        assert int(during_a[0].item()) == 3
        assert int(grown_a[0].item()) == 5
        assert int(during_b[0].item()) == 9
        scope.clear()
