"""SASS and CUDA regression guards for relaxed spin-poll loops (zero CCTL.IVALL in loops).

On SM120/SM121/SM103, ``ld.acquire.{gpu,sys}`` lowers to ``LDG.E.STRONG.{GPU,SYS}``
followed by ``CCTL.IVALL`` (which wipes the entire 64 KB LDG L1D cache on every
poll iteration).  Spin-wait helpers instead poll with ``ld.relaxed.{gpu,sys}``
(``LDG.E.STRONG.{GPU,SYS}``, zero ``CCTL.IVALL``) and emit a single
``fence.acquire.{gpu,sys}`` (one ``CCTL.IVALL``) upon loop exit per PTX ISA 9.5
Section 8.8 Acquire Pattern #3.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64
import pytest
import torch

from b12x._lib.intrinsics.sync import (
    spin_wait_global_eq_i32,
    spin_wait_global_ge_i32,
    st_global_release_i32,
    st_release_gpu_u32,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.comm.pcie._cute_intrinsics import spin_until_changed_acquire_gpu
from b12x.comm.roce._cute_intrinsics import (
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
)
from b12x.moe._shared.kernels.dynamic.sync import _spin_wait_global_eq_i32

_LABEL_RE = re.compile(r"^\s*(\.L_[A-Za-z0-9_]+)\s*:")
_INST_RE = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/\s+(.+?)\s*;")
_BRA_TARGET_RE = re.compile(r"(\.L_[A-Za-z0-9_]+)\b")


def _disassemble_cubin(cubin_path: Path) -> str:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        pytest.skip("nvdisasm is required for SASS spin-poll verification")
    return subprocess.check_output(
        [nvdisasm, str(cubin_path)],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _find_backward_loop_instructions(disasm: str) -> tuple[list[list[str]], list[str]]:
    """Return (list of backward-branch loop instruction slices, all instructions)."""
    labels: dict[str, int] = {}
    insts: list[str] = []
    for line in disasm.splitlines():
        lm = _LABEL_RE.match(line)
        if lm:
            labels[lm.group(1)] = len(insts)
            continue
        im = _INST_RE.search(line)
        if im:
            insts.append(im.group(1))

    loops: list[list[str]] = []
    for idx, text in enumerate(insts):
        if "BRA" not in text:
            continue
        bm = _BRA_TARGET_RE.search(text)
        if bm and bm.group(1) in labels:
            target = labels[bm.group(1)]
            if target < idx:
                loops.append(insts[target : idx + 1])
    return loops, insts


class _SpinWaitProbe:
    def __init__(self, kind: str):
        self.kind = kind

    @cute.kernel
    def kernel(
        self,
        flag_addr: Int64,
        data_addr: Int64,
        out_addr: Int64,
        expected: Int32,
        expected_u64: Uint64,
        timeout_us: Uint32,
    ) -> None:
        if cutlass.const_expr(self.kind == "sync_eq"):
            spin_wait_global_eq_i32(flag_addr, expected)
        elif cutlass.const_expr(self.kind == "sync_ge"):
            spin_wait_global_ge_i32(flag_addr, expected)
        elif cutlass.const_expr(self.kind == "dynamic_eq"):
            _spin_wait_global_eq_i32(flag_addr, expected)
        elif cutlass.const_expr(self.kind == "pcie_changed_gpu"):
            spin_until_changed_acquire_gpu(flag_addr, Uint32(expected))
        elif cutlass.const_expr(self.kind == "roce_gpu_u64"):
            spin_until_eq_acquire_gpu_u64(flag_addr, expected_u64)
        elif cutlass.const_expr(self.kind == "roce_sys_u64"):
            spin_until_eq_acquire_sys_u64(flag_addr, expected_u64, timeout_us)
        else:
            raise ValueError(self.kind)
        data_ptr = cute.make_ptr(
            Int32, data_addr, cute.AddressSpace.gmem, assumed_align=4
        )
        out_ptr = cute.make_ptr(
            Int32, out_addr, cute.AddressSpace.gmem, assumed_align=4
        )
        cute.arch.store(out_ptr, cute.arch.load(data_ptr, Int32))

    @cute.jit
    def __call__(
        self,
        flag_addr: Int64,
        data_addr: Int64,
        out_addr: Int64,
        expected: Int32,
        expected_u64: Uint64,
        timeout_us: Uint32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            flag_addr, data_addr, out_addr, expected, expected_u64, timeout_us
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize(
    "kind,expected_ldg",
    [
        ("sync_eq", "LDG.E.STRONG.GPU"),
        ("sync_ge", "LDG.E.STRONG.GPU"),
        ("dynamic_eq", "LDG.E.STRONG.GPU"),
        ("pcie_changed_gpu", "LDG.E.STRONG.GPU"),
        ("roce_gpu_u64", "LDG.E.64.STRONG.GPU"),
        ("roce_sys_u64", "LDG.E.64.STRONG.SYS"),
    ],
)
def test_spin_wait_helpers_emit_zero_cctl_ivall_inside_poll_loop(
    kind: str, expected_ldg: str, arch: str, tmp_path
) -> None:
    if shutil.which("nvdisasm") is None:
        pytest.skip("nvdisasm is required for SASS spin-poll verification")
    cute.compile(
        _SpinWaitProbe(kind),
        Int64(16),
        Int64(32),
        Int64(48),
        Int32(0),
        Uint64(1),
        Uint32(100),
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-cubin --dump-dir {tmp_path}",
    )
    cubins = list(Path(tmp_path).glob("*.cubin"))
    assert cubins, f"Expected compiled cubin in {tmp_path}"
    disasm = _disassemble_cubin(cubins[0])
    loops, all_insts = _find_backward_loop_instructions(disasm)
    poll_loops = [loop for loop in loops if any(expected_ldg in insn for insn in loop)]
    assert poll_loops, f"Expected a poll loop containing {expected_ldg} in:\n{disasm}"
    for loop in poll_loops:
        assert not any("CCTL.IVALL" in insn for insn in loop), (
            f"Found CCTL.IVALL inside spin-poll loop for {kind} on {arch}:\n"
            + "\n".join(loop)
        )
    assert any("CCTL.IVALL" in insn for insn in all_insts), (
        f"Expected single exit CCTL.IVALL for {kind} on {arch}:\n{disasm}"
    )


class _HandoffLitmusKernel:
    """Two-CTA release-acquire litmus test with L1D pre-warmed to stale data."""

    def __init__(self, use_ge: bool):
        self.use_ge = use_ge

    @cute.kernel
    def kernel(
        self,
        armed_addr: Int64,
        flag_addr: Int64,
        payload_addr: Int64,
        out_addr: Int64,
        expected_val: Int32,
        target_flag: Int32,
    ) -> None:
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        payload_ptr = cute.make_ptr(
            Int32, payload_addr, cute.AddressSpace.gmem, assumed_align=4
        )
        out_ptr = cute.make_ptr(
            Int32, out_addr, cute.AddressSpace.gmem, assumed_align=4
        )
        if bidx == Int32(0):
            if tidx == Int32(0):
                # Wait until consumer has cached the stale payload value in L1D.
                spin_wait_global_eq_i32(armed_addr, Int32(0))
                cute.arch.store(payload_ptr, expected_val)
                st_global_release_i32(flag_addr, target_flag)
        else:
            if tidx == Int32(0):
                # Pre-warm consumer L1D with the initial stale payload value before polling.
                stale = cute.arch.load(payload_ptr, Int32)
                cute.arch.store(out_ptr + Int64(1), stale)
                st_release_gpu_u32(armed_addr, Uint32(1))
                if cutlass.const_expr(self.use_ge):
                    spin_wait_global_ge_i32(flag_addr, target_flag)
                else:
                    spin_wait_global_eq_i32(flag_addr, Int32(0))
                fresh = cute.arch.load(payload_ptr, Int32)
                cute.arch.store(out_ptr, fresh)

    @cute.jit
    def __call__(
        self,
        armed_addr: Int64,
        flag_addr: Int64,
        payload_addr: Int64,
        out_addr: Int64,
        expected_val: Int32,
        target_flag: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            armed_addr, flag_addr, payload_addr, out_addr, expected_val, target_flag
        ).launch(grid=(2, 1, 1), block=(32, 1, 1), stream=stream)


@pytest.mark.parametrize("use_ge", [False, True])
def test_spin_wait_release_acquire_handoff_gpu(use_ge: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()
    armed = torch.zeros(1, dtype=torch.int32, device=device)
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    payload = torch.zeros(1, dtype=torch.int32, device=device)
    out = torch.zeros(2, dtype=torch.int32, device=device)
    compiled = cute.compile(
        _HandoffLitmusKernel(use_ge),
        Int64(armed.data_ptr()),
        Int64(flag.data_ptr()),
        Int64(payload.data_ptr()),
        Int64(out.data_ptr()),
        Int32(1),
        Int32(1),
        stream,
    )
    for step in range(1, 201):
        armed.zero_()
        flag.zero_()
        payload.fill_(-step)
        out.zero_()
        compiled(
            Int64(armed.data_ptr()),
            Int64(flag.data_ptr()),
            Int64(payload.data_ptr()),
            Int64(out.data_ptr()),
            Int32(step * 17 + 3),
            Int32(step),
            stream,
        )
        torch.cuda.synchronize()
        assert int(out[1].item()) == -step
        assert int(out[0].item()) == step * 17 + 3
