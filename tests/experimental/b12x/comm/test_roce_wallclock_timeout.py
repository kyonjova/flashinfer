"""Wall-clock %globaltimer PTX and live CUDA tests for RoCE flag polling."""

from __future__ import annotations

import threading
import time

import pytest
import torch

cuda = pytest.importorskip("cuda.bindings.driver")
cutlass = pytest.importorskip("cutlass")
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32, Int64, Uint32, Uint64  # noqa: E402

from b12x.comm.roce._cute_intrinsics import (  # noqa: E402
    HOST_POLL_SLEEP_NS,
    spin_until_eq_acquire_sys_u64,
    st_release_gpu_u64,
)
from b12x.comm.roce.roce_oneshot import RoceOneshotAllReduce  # noqa: E402


class _WallclockSpinProbe:
    """Single-thread probe exercising wall-clock %globaltimer timeout semantics."""

    def __init__(self, sleep_ns: int = 0) -> None:
        self._sleep_ns = sleep_ns

    @cute.jit
    def __call__(
        self,
        flag_ptr: Int64,
        status_ptr: Int64,
        expected: Uint64,
        spin_limit: Uint32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(flag_ptr, status_ptr, expected, spin_limit).launch(
            grid=(1, 1, 1),
            block=[32, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        flag_ptr: Int64,
        status_ptr: Int64,
        expected: Uint64,
        spin_limit: Uint32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        if Int32(tidx) == Int32(0):
            timed_out = spin_until_eq_acquire_sys_u64(
                flag_ptr, expected, spin_limit, sleep_ns=self._sleep_ns
            )
            st_release_gpu_u64(status_ptr, Uint64(timed_out))


@pytest.mark.parametrize("arch", ["sm_121a", "sm_120a", "sm_103a"])
@pytest.mark.parametrize("sleep_ns", [0, HOST_POLL_SLEEP_NS])
def test_spin_until_eq_acquire_sys_ptx_wallclock_contract(
    sleep_ns: int, arch: str, tmp_path
) -> None:
    compiled = cute.compile(
        _WallclockSpinProbe(sleep_ns),
        Int64(16),
        Int64(16),
        Uint64(1),
        Uint32(1),
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = compiled.__ptx__
    assert ptx and f".target {arch}" in ptx
    for token in (
        "ld.relaxed.sys.global.u64",
        "fence.acquire.sys;",
        "%globaltimer",
        "mul.wide.u32",
        "sub.u64",
        "setp.ge.u64",
    ):
        assert token in ptx, (arch, sleep_ns, token)
    assert "ld.acquire.sys.global.u64" not in ptx, (arch, sleep_ns)

    # First relaxed poll load must precede %globaltimer so ready flags incur zero timer reads.
    assert ptx.index("ld.relaxed.sys.global.u64") < ptx.index("%globaltimer")
    if sleep_ns > 0:
        assert f"nanosleep.u32 {sleep_ns};" in ptx
    else:
        assert "nanosleep.u32" not in ptx


@pytest.mark.parametrize("sleep_ns", [0, HOST_POLL_SLEEP_NS])
def test_spin_until_eq_acquire_sys_wallclock_timeout_gpu(sleep_ns: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("wall-clock %globaltimer execution test requires a CUDA device")
    from b12x._lib.utils.device import current_cuda_stream

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()
    compiled = cute.compile(
        _WallclockSpinProbe(sleep_ns),
        Int64(16),
        Int64(16),
        Uint64(1),
        Uint32(1),
        stream,
    )

    host_flag = torch.zeros(1, dtype=torch.uint64, pin_memory=True)
    host_flag_np = host_flag.numpy()
    flag_dev_ptr = RoceOneshotAllReduce._device_pointer(host_flag.data_ptr(), device)
    status_gpu = torch.zeros(1, dtype=torch.uint64, device=device)

    def run(
        expected: int, limit_us: int, ptr: int = flag_dev_ptr, fn=compiled
    ) -> tuple[int, float]:
        t0 = time.perf_counter()
        fn(
            Int64(ptr),
            Int64(status_gpu.data_ptr()),
            Uint64(expected),
            Uint32(limit_us),
            stream,
        )
        torch.cuda.synchronize(device)
        return int(status_gpu[0].item()), (time.perf_counter() - t0) * 1e3

    # Immediate hit succeeds even when limit == 0 (first probe precedes %globaltimer).
    host_flag_np[0] = 1
    timed_out, _ = run(1, 0)
    assert timed_out == 0

    # Missing flag enforces wall-clock %globaltimer deadlines across microsecond to 100 ms scales.
    host_flag_np[0] = 0
    for limit_us, lo_ms, hi_ms in (
        (0, 0.0, 5.0),
        (1, 0.0, 5.0),
        (64, 0.0, 5.0),
        (800, 0.6, 5.0),
        (100_000, 95.0, 250.0),
    ):
        timed_out, elapsed_ms = run(1, limit_us)
        assert timed_out == 1
        assert lo_ms <= elapsed_ms <= hi_ms, (
            f"sleep_ns={sleep_ns} limit={limit_us} us waited {elapsed_ms:.2f} ms"
        )

    # Sensitivity guard that deterministically fails under poll-counting on discrete PCIe GPUs:
    # 100k device-memory polls finish in ~5-15 ms without %globaltimer (for both sleep_ns=0 and 128).
    gpu_flag = torch.zeros(1, dtype=torch.uint64, device=device)
    timed_out, elapsed_ms = run(1, 100_000, gpu_flag.data_ptr())
    assert timed_out == 1
    assert 95.0 <= elapsed_ms <= 250.0, (
        f"gpu_flag sleep_ns={sleep_ns} limit=100_000 us waited {elapsed_ms:.2f} ms"
    )

    # Large sleep_ns=10_000 ns guard: 20k polls take >= 200 ms without %globaltimer.
    if sleep_ns == 0:
        slow_sleep = cute.compile(
            _WallclockSpinProbe(10_000),
            Int64(16),
            Int64(16),
            Uint64(1),
            Uint32(1),
            stream,
        )
        host_flag_np[0] = 1
        timed_out, _ = run(1, 0, fn=slow_sleep)
        assert timed_out == 0
        host_flag_np[0] = 0
        timed_out, elapsed_ms = run(1, 20_000, fn=slow_sleep)
        assert timed_out == 1
        assert 18.0 <= elapsed_ms <= 50.0, (
            f"sleep_ns=10_000 limit=20_000 us waited {elapsed_ms:.2f} ms"
        )

    # Wide u64 multiply must not truncate at 2^32 ns (4_294_968 us wraps to 704 ns in u32)
    # or overflow at u32::MAX (4,294.97 s).
    for expected, limit_us in ((41, 4_294_968), (42, 0xFFFFFFFF)):

        def _delayed_writer(value: int = expected) -> None:
            time.sleep(0.005)
            host_flag_np[0] = value

        thread = threading.Thread(target=_delayed_writer, daemon=True)
        thread.start()
        timed_out, _ = run(expected, limit_us)
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert timed_out == 0, f"sleep_ns={sleep_ns} limit={limit_us} timed out early"
