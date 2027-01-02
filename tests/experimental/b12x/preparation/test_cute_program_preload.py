"""CPU + CUDA regression tests for eager CuTe program device-loading in ``load_programs``.

CUTLASS defers ``cuda_load_to_device()`` / ``cuKernelSetAttribute()`` until a
``JitCompiledFunction`` creates its ``_default_executor`` via ``.to(None)``.
If that lazy load fires for the first time while ``_StreamGate.hold()`` blocks
a CUDA stream, the CUDA driver waits for queued device work while the GPU waits
for the host thread to release the stream gate, causing a deterministic
host-GPU deadlock.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import os
import subprocess
import sys
import textwrap
import threading
import weakref

import pytest
import torch

from b12x._lib import compile_plan, compiler
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    load_materialized_programs,
    load_programs,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.preparation import (
    DetectedDevice,
    MemoryRequirements,
    Plan,
    PreparationSession,
    PreparedCall,
    _measurement,
)
from b12x.preparation._cache import SelectionCache

from .test_defaults import Query, contract


class _FakeJitModule:
    def __init__(self) -> None:
        self._unloaded = False

    def is_unloaded(self) -> bool:
        return self._unloaded

    def unload(self) -> None:
        self._unloaded = True


class _FakeJitExecutor:
    def __init__(
        self,
        module: _FakeJitModule,
        owner=None,
        *,
        generation: int = 1,
    ):
        self.jit_module = module
        self.owner = owner
        self.generation = generation
        self.run_calls: list[tuple[object, ...]] = []

    def run_compiled_program(self, exe_args):
        if self.jit_module.is_unloaded():
            raise RuntimeError("executed unloaded fake CuTe module")
        self.run_calls.append(tuple(exe_args))
        return (self.generation, *exe_args)


class _FakeCuTeExecutable:
    """Mimics CUTLASS ``CudaDialectJitCompiledFunction`` lazy ``.to(None)``."""

    def __init__(
        self,
        *,
        on_device_load=None,
        fail_load: Exception | None = None,
        retain_owner_on_executor: bool = False,
    ) -> None:
        self._executor_lock = threading.RLock()
        self._default_executor = None
        self.jit_module: _FakeJitModule | None = None
        self.to_calls: list[tuple[object, bool]] = []
        self._on_device_load = on_device_load
        self._fail_load = fail_load
        self._retain_owner_on_executor = retain_owner_on_executor
        self._generation = 0

    def to(self, device=None):
        with self._executor_lock:
            is_proxy = isinstance(self, weakref.ProxyTypes)
            self.to_calls.append((device, is_proxy))
            if self._on_device_load is not None:
                self._on_device_load(device)
            if self._fail_load is not None:
                raise self._fail_load
            if self.jit_module is None or self.jit_module.is_unloaded():
                self.jit_module = _FakeJitModule()
                self._generation += 1
            owner = self if self._retain_owner_on_executor else None
            return _FakeJitExecutor(self.jit_module, owner, generation=self._generation)

    def generate_execution_args(self, *args):
        return list(args), list(args)

    def run_compiled_program(self, exe_args):
        with self._executor_lock:
            if self._default_executor is None:
                self._default_executor = weakref.proxy(self).to(None)
        return self._default_executor.run_compiled_program(exe_args)

    def __call__(self, *args):
        exe_args, _ = self.generate_execution_args(*args)
        executor = self._default_executor
        if executor is not None:
            return executor.run_compiled_program(exe_args)
        return self.run_compiled_program(exe_args)


class _FakeCudaEvent:
    def __init__(self, *, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing
        self.recorded = 0

    def record(self, stream=None) -> None:
        self.recorded += 1

    def elapsed_time(self, other: _FakeCudaEvent) -> float:
        return 0.01


def _cpu_session(tmp_path, **kwargs) -> PreparationSession:
    engine = PreparationSession(device=DetectedDevice(None, None), **kwargs)
    engine._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return engine


def _synthetic_plan(*, materialize) -> Plan:
    return Plan(
        contract=contract(),
        query=Query(4),
        _compile_jobs=lambda _c, _d: (),
        _memory_requirements=lambda _c, _d: MemoryRequirements(),
        _materialize=materialize,
    )


def test_load_programs_preloads_cute_before_stream_gate_prevents_deadlock(monkeypatch):
    """Preloading CuTe programs before ``_StreamGate.hold()`` prevents lazy-load deadlock."""
    gate_held = False

    def forbid_load_under_gate(_device):
        if gate_held:
            raise AssertionError(
                "host-GPU deadlock: lazy CuTe cuda_load_to_device() fired inside _StreamGate"
            )

    class _FakeGate:
        @contextmanager
        def hold(self, _stream):
            nonlocal gate_held
            gate_held = True
            try:
                yield
            finally:
                gate_held = False

    monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: object())

    primary_key = ProgramKey("cute", "11" * 32, "primary_cute")
    branch_direct_key = ProgramKey("cute", "22" * 32, "route_grp_16_direct")
    branch_run_key = ProgramKey("cute", "33" * 32, "route_grp_16_run_compiled")
    deferred_key = ProgramKey("cute", "44" * 32, "deferred_cute")

    primary_exe = _FakeCuTeExecutable(on_device_load=forbid_load_under_gate)
    branch_direct_exe = _FakeCuTeExecutable(on_device_load=forbid_load_under_gate)
    branch_run_exe = _FakeCuTeExecutable(on_device_load=forbid_load_under_gate)
    deferred_exe = _FakeCuTeExecutable(on_device_load=forbid_load_under_gate)

    primary_prog = CompiledCuTeProgram(primary_exe, primary_key)
    branch_direct_prog = CompiledCuTeProgram(branch_direct_exe, branch_direct_key)
    branch_run_prog = CompiledCuTeProgram(branch_run_exe, branch_run_key)
    deferred_prog = CompiledCuTeProgram(deferred_exe, deferred_key)

    deferred_carrier = DeferredCuTeKernel(deferred_key, ("cute", "preload", "deferred"))
    monkeypatch.setattr(
        compiler,
        "_memory_cache_get",
        lambda key: deferred_prog if key == ("cute", "preload", "deferred") else None,
    )

    # Nested containers + deferred carriers are all eagerly preloaded before any gate.
    payload = {
        "primary": primary_prog,
        "branches": (branch_direct_prog, [branch_run_prog, None]),
        "deferred": deferred_carrier,
    }
    assert load_programs(payload) is payload

    for exe in (primary_exe, branch_direct_exe, branch_run_exe, deferred_exe):
        assert exe._default_executor is not None
        assert exe.jit_module is not None
        assert exe.to_calls == [(None, True)]

    # Calling load_programs() again is idempotent (no redundant .to(None)).
    load_programs(payload)
    for exe in (primary_exe, branch_direct_exe, branch_run_exe, deferred_exe):
        assert len(exe.to_calls) == 1

    # Simulate _TimedCall.replay() where producer 0 hits primary_prog (like _prime()),
    # and producer 1 hits unprimed branch kernels inside _StreamGate.hold().
    active_branch = [0]
    outputs = []

    def invoke():
        if active_branch[0] == 0:
            outputs.append(primary_prog("p0"))
        else:
            outputs.append(branch_direct_prog("b1"))
            outputs.append(compiler.run_compiled(branch_run_prog, ("b2",)))
            outputs.append(deferred_carrier("b3"))

    call = PreparedCall(
        run=invoke,
        produce=lambda: active_branch.__setitem__(0, 0),
        benchmark_producers=(
            lambda: active_branch.__setitem__(0, 0),
            lambda: active_branch.__setitem__(0, 1),
        ),
    )
    timer = _measurement._TimedCall(call, None, 1, _FakeGate())
    timer.replay()

    assert outputs == [(1, "p0"), (1, "b1"), (1, "b2"), (1, "b3")]
    for exe in (primary_exe, branch_direct_exe, branch_run_exe, deferred_exe):
        assert len(exe.to_calls) == 1


def test_load_programs_cute_preload_retains_no_strong_references():
    """Preloading binds ``to`` to ``weakref.proxy(exe)`` so executor back-refs never cycle."""
    key = ProgramKey("cute", "55" * 32, "gc_safe_cute")

    def _build_and_load():
        # Retain ``self`` on the returned executor: if ``load_programs`` invoked
        # ``executable.to(None)`` with a strong ``self``, this would create a
        # reference cycle that stays alive under ``gc.disable()``.
        exe = _FakeCuTeExecutable(retain_owner_on_executor=True)
        prog = CompiledCuTeProgram(exe, key)
        load_programs(prog)
        assert exe._default_executor is not None
        assert exe.jit_module is not None
        assert exe.to_calls == [(None, True)]
        assert isinstance(exe._default_executor.owner, weakref.ProxyTypes)
        return (
            weakref.ref(prog),
            weakref.ref(exe),
            weakref.ref(exe._default_executor),
            weakref.ref(exe.jit_module),
        )

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        prog_ref, exe_ref, exec_ref, mod_ref = _build_and_load()
        # With MethodType(..., weakref.proxy(exe)), zero reference cycles exist:
        # refcount drops to 0 immediately even while cyclic GC is disabled.
        assert prog_ref() is None
        assert exe_ref() is None
        assert exec_ref() is None
        assert mod_ref() is None
        assert compile_plan._RESIDENT_PROGRAMS.get(key) is None
    finally:
        if was_enabled:
            gc.enable()

    # Non-weakrefable slotted executables still preload cleanly without TypeError.
    class _SlottedExecutable:
        __slots__ = ("_default_executor", "to_calls")

        def __init__(self) -> None:
            self._default_executor = None
            self.to_calls: list[object] = []

        def to(self, device=None):
            self.to_calls.append(device)
            return ("slotted_exec", device)

    slotted_exe = _SlottedExecutable()
    slotted_prog = CompiledCuTeProgram(
        slotted_exe, ProgramKey("cute", "56" * 32, "slotted_cute")
    )
    load_programs(slotted_prog)
    assert slotted_exe._default_executor == ("slotted_exec", None)
    assert slotted_exe.to_calls == [None]


def test_load_programs_reloads_unloaded_cute_module_and_clears_stale_caches():
    """Reloading an unloaded CuTe jit_module clears both wrapper and unwrapped caches."""
    key = ProgramKey("cute", "66" * 32, "reloadable_cute")
    exe = _FakeCuTeExecutable()
    prog = CompiledCuTeProgram(exe, key)

    with compile_plan.retain_compiled_programs() as retained:
        load_programs(prog)
        assert compiler.run_compiled(prog, ("first",)) == (1, "first")
        # Also populate _b12x_cached_default_executor directly on the unwrapped executable.
        assert compiler.run_compiled(exe, ("unwrapped",)) == (1, "unwrapped")
        assert "_b12x_cached_default_executor" in prog.__dict__
        assert "_b12x_cached_default_executor" in exe.__dict__
        assert (
            compile_plan.unloaded_retained_programs(
                retained, programs=(key,), require_resident=True
            )
            == ()
        )

        # Simulate module unload; unloaded_retained_programs must report it.
        assert exe.jit_module is not None
        exe.jit_module.unload()
        assert compile_plan.unloaded_retained_programs(
            retained, programs=(key,), require_resident=True
        ) == (f"cute:{key.name} (module not loaded)",)

        # Re-running load_programs reloads jit_module and clears both wrapper and
        # unwrapped cached-executor slots so neither path touches the dead module.
        load_programs(prog)
        assert len(exe.to_calls) == 2
        assert "_b12x_cached_default_executor" not in prog.__dict__
        assert "_b12x_cached_default_executor" not in exe.__dict__
        assert (
            compile_plan.unloaded_retained_programs(
                retained, programs=(key,), require_resident=True
            )
            == ()
        )
        assert compiler.run_compiled(prog, ("second",)) == (2, "second")
        assert compiler.run_compiled(exe, ("third",)) == (2, "third")


def test_load_programs_rejects_unloaded_cute_under_frozen_resolution_and_allows_loaded():
    """Frozen kernel resolution blocks unloaded CuTe device loads while allowing loaded ones."""
    unloaded_key = ProgramKey("cute", "77" * 32, "frozen_unloaded_cute")
    loaded_key = ProgramKey("cute", "78" * 32, "frozen_loaded_cute")

    unloaded_exe = _FakeCuTeExecutable()
    unloaded_prog = CompiledCuTeProgram(unloaded_exe, unloaded_key)

    loaded_exe = _FakeCuTeExecutable()
    loaded_prog = CompiledCuTeProgram(loaded_exe, loaded_key)
    load_programs(loaded_prog)
    assert len(loaded_exe.to_calls) == 1

    with (
        compile_plan.retain_compiled_programs() as retained,
        kernel_resolution_guard("test-freeze"),
    ):
        with pytest.raises(KernelResolutionFrozenError, match="prepared CuTe module"):
            load_programs(unloaded_prog)
        assert unloaded_exe.to_calls == []
        assert unloaded_exe._default_executor is None
        assert id(unloaded_prog) not in retained.owners

        # Already-loaded CuTe programs remain a safe no-op under freeze.
        load_programs(loaded_prog)
        assert len(loaded_exe.to_calls) == 1
        assert id(loaded_prog) in retained.owners


def test_offline_compile_worker_forbids_load_programs_and_compile_jobs_skip_it(
    monkeypatch,
):
    """Offline CompilePool workers reject load_programs(); compile factories skip it."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from b12x.attention.fused_rope_nvfp4_kv import _impl as rope_nvfp4_impl
    from b12x.moe import fused_router_permute

    key = ProgramKey("cute", "79" * 32, "offline_no_jit_cute")
    no_jit_exe = _FakeCuTeExecutable(
        fail_load=RuntimeError("no_jit_engine: cannot load CUDA library offline")
    )
    no_jit_prog = CompiledCuTeProgram(no_jit_exe, key)

    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_a, **_kw: SimpleNamespace(cuda_stream=0),
    )
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
    assert compile_plan.offline_compile_worker_active() is True
    with pytest.raises(RuntimeError, match="offline compile workers"):
        load_programs(no_jit_prog)
    with pytest.raises(RuntimeError, match="offline compile workers"):
        load_materialized_programs(no_jit_prog)
    assert no_jit_exe.to_calls == []

    # Verify attention.fused_rope_nvfp4_kv compile factory succeeds in offline worker mode
    # (when CompilePool runs CompileJob with no_jit_engine=True and CUDA_VISIBLE_DEVICES="").
    rope_nvfp4_impl.clear_caches()
    monkeypatch.setattr(rope_nvfp4_impl, "b12x_compile", lambda *_a, **_kw: no_jit_prog)
    monkeypatch.setattr(
        rope_nvfp4_impl,
        "make_fake_tensor",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(rope_nvfp4_impl.cuda, "CUstream", lambda *_a, **_kw: object())
    try:
        out_rope = rope_nvfp4_impl.compile_fused_rope_nvfp4_kv_write(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=128,
            page_size=64,
            rope_interleaved=False,
            has_qk_norm=False,
            norm_weight_bf16=False,
            norm_unit_offset=False,
            kv_4o6_v=False,
            use_pdl=False,
            device=torch.device("cuda", 0),
        )
        assert out_rope is no_jit_prog
        assert no_jit_exe.to_calls == []
    finally:
        rope_nvfp4_impl.clear_caches()

    # Verify moe.fused_router_permute compile factory also skips load_programs offline.
    fused_router_permute.clear_caches()
    monkeypatch.setattr(
        fused_router_permute, "b12x_compile", lambda *_a, **_kw: no_jit_prog
    )
    monkeypatch.setattr(
        fused_router_permute,
        "make_fake_tensor",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        fused_router_permute.cuda, "CUstream", lambda *_a, **_kw: object()
    )
    try:
        out_router = fused_router_permute.compile_fused_router_permute(
            num_experts=64,
            top_k=4,
            routing_mode="softmax",
            n_group=None,
            topk_group=None,
            renormalize=True,
            has_bias=False,
            logits_bf16=True,
            bias_bf16=False,
            use_pdl=False,
            device=torch.device("cuda", 0),
        )
        assert out_router is no_jit_prog
        assert no_jit_exe.to_calls == []
    finally:
        fused_router_permute.clear_caches()

    # Outside offline workers, eager compile_fused_rope_nvfp4_kv_write still preloads.
    eager_exe = _FakeCuTeExecutable()
    eager_prog = CompiledCuTeProgram(
        eager_exe, ProgramKey("cute", "7a" * 32, "eager_rope_cute")
    )
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    assert compile_plan.offline_compile_worker_active() is False
    monkeypatch.setattr(rope_nvfp4_impl, "b12x_compile", lambda *_a, **_kw: eager_prog)
    try:
        assert (
            rope_nvfp4_impl.compile_fused_rope_nvfp4_kv_write(
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=128,
                rope_dim=128,
                page_size=64,
                rope_interleaved=False,
                has_qk_norm=False,
                norm_weight_bf16=False,
                norm_unit_offset=False,
                kv_4o6_v=False,
                use_pdl=False,
                device=torch.device("cuda", 0),
            )
            is eager_prog
        )
        assert eager_exe._default_executor is not None
        assert eager_exe.to_calls == [(None, True)]
    finally:
        rope_nvfp4_impl.clear_caches()


def test_compile_fused_router_permute_does_not_cache_planning_or_deferred(monkeypatch):
    """``compile_fused_router_permute`` must not cache deferred/planning entries."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from b12x.moe import fused_router_permute

    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_a, **_kw: SimpleNamespace(cuda_stream=0),
    )
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(
        fused_router_permute,
        "make_fake_tensor",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        fused_router_permute.cuda, "CUstream", lambda *_a, **_kw: object()
    )

    deferred_key = ProgramKey("cute", "7b" * 32, "planned_router_permute")
    deferred_carrier = DeferredCuTeKernel(deferred_key, ("cute", "router", "planned"))
    real_exe = _FakeCuTeExecutable()
    real_prog = CompiledCuTeProgram(
        real_exe, ProgramKey("cute", "7c" * 32, "compiled_router_permute")
    )

    call_kwargs = dict(
        num_experts=64,
        top_k=4,
        routing_mode="softmax",
        n_group=None,
        topk_group=None,
        renormalize=True,
        has_bias=False,
        logits_bf16=True,
        bias_bf16=False,
        use_pdl=False,
        device=torch.device("cuda", 0),
    )

    fused_router_permute.clear_caches()
    try:
        # Under plan_compilations(), deferred carriers must neither load nor enter _PROGRAM_CACHE.
        monkeypatch.setattr(
            fused_router_permute, "b12x_compile", lambda *_a, **_kw: deferred_carrier
        )
        with compile_plan.plan_compilations():
            planned = fused_router_permute.compile_fused_router_permute(**call_kwargs)
        assert planned is deferred_carrier
        assert len(fused_router_permute._PROGRAM_CACHE) == 0

        # A DeferredCuTeKernel returned outside planning() must also stay out of _PROGRAM_CACHE.
        outside_deferred = fused_router_permute.compile_fused_router_permute(
            **call_kwargs
        )
        assert outside_deferred is deferred_carrier
        assert len(fused_router_permute._PROGRAM_CACHE) == 0

        # Under plan_compilations(), even a CompiledCuTeProgram must neither load nor cache.
        monkeypatch.setattr(
            fused_router_permute, "b12x_compile", lambda *_a, **_kw: real_prog
        )
        with compile_plan.plan_compilations():
            planned_real = fused_router_permute.compile_fused_router_permute(
                **call_kwargs
            )
        assert planned_real is real_prog
        assert real_exe._default_executor is None
        assert real_exe.to_calls == []
        assert len(fused_router_permute._PROGRAM_CACHE) == 0

        # Outside planning(), a real compiled program is preloaded and cached;
        # subsequent calls hit _PROGRAM_CACHE without re-invoking b12x_compile.
        compile_calls = 0

        def _compile_real(*_a, **_kw):
            nonlocal compile_calls
            compile_calls += 1
            return real_prog

        monkeypatch.setattr(fused_router_permute, "b12x_compile", _compile_real)
        compiled = fused_router_permute.compile_fused_router_permute(**call_kwargs)
        assert compiled is real_prog
        assert compile_calls == 1
        assert real_exe._default_executor is not None
        assert real_exe.to_calls == [(None, True)]
        assert len(fused_router_permute._PROGRAM_CACHE) == 1

        cached = fused_router_permute.compile_fused_router_permute(**call_kwargs)
        assert cached is real_prog
        assert compile_calls == 1
        assert len(real_exe.to_calls) == 1
    finally:
        fused_router_permute.clear_caches()


def test_preparation_session_preloads_cute_and_rejects_hidden_unloaded_cute_closure(
    tmp_path, monkeypatch
):
    """PreparationSession preloads reachable CuTe programs and rejects hidden unloaded ones."""
    direct_key = ProgramKey("cute", "81" * 32, "session_direct_cute")
    deferred_key = ProgramKey("cute", "82" * 32, "session_deferred_cute")
    hidden_key = ProgramKey("cute", "83" * 32, "session_hidden_cute")

    direct_exe = _FakeCuTeExecutable()
    deferred_exe = _FakeCuTeExecutable()
    direct_prog = CompiledCuTeProgram(direct_exe, direct_key)
    deferred_prog = CompiledCuTeProgram(deferred_exe, deferred_key)
    deferred_carrier = DeferredCuTeKernel(deferred_key, ("session", "deferred"))

    monkeypatch.setattr(
        compiler,
        "_memory_cache_get",
        lambda key: deferred_prog if key == ("session", "deferred") else None,
    )

    @dataclass
    class _State:
        direct: object
        deferred: object

    plan_ok = _synthetic_plan(
        materialize=lambda _sel, _dev: _State(
            direct=direct_prog, deferred=deferred_carrier
        )
    )

    with _cpu_session(
        tmp_path / "ok", autotune=False, prime=False, compile_workers=0
    ) as engine:
        engine.prepare(
            (
                plan_ok.request(
                    name="cute-state",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert (
            direct_exe._default_executor is not None and len(direct_exe.to_calls) == 1
        )
        assert (
            deferred_exe._default_executor is not None
            and len(deferred_exe.to_calls) == 1
        )
        engine.freeze()
        assert direct_prog(10) == (1, 10)
        assert compiler.run_compiled(direct_prog, (11,)) == (1, 11)
        assert deferred_carrier(12) == (1, 12)
        assert len(direct_exe.to_calls) == 1
        assert len(deferred_exe.to_calls) == 1

    # Hidden unloaded CompiledCuTeProgram recorded in retained fails loudly before freeze.
    hidden_exe = _FakeCuTeExecutable()
    hidden_prog = CompiledCuTeProgram(hidden_exe, hidden_key)

    def _materialize_hidden(_sel, _dev):
        compile_plan.record_program(hidden_key, hidden_prog)
        return lambda: hidden_prog(1)

    plan_hidden = _synthetic_plan(materialize=_materialize_hidden)
    with _cpu_session(
        tmp_path / "hidden", autotune=False, prime=False, compile_workers=0
    ) as engine:
        with pytest.raises(RuntimeError, match="preparation left unloaded programs"):
            engine.prepare(
                (
                    plan_hidden.request(
                        name="hidden-cute",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )


def test_load_programs_ignores_plain_callables_and_propagates_to_errors():
    """Plain callable wrappers remain unaffected and load errors leave state clean."""
    plain_key = ProgramKey("cute", "91" * 32, "plain_callable_cute")
    plain_prog = CompiledCuTeProgram(lambda x: x + 1, plain_key)
    with compile_plan.retain_compiled_programs() as retained:
        assert load_programs(plain_prog) is plain_prog
        assert compile_plan._RESIDENT_PROGRAMS.get(plain_key) is plain_prog
        assert id(plain_prog) in retained.owners
        assert (
            compile_plan.unloaded_retained_programs(
                retained, programs=(plain_key,), require_resident=True
            )
            == ()
        )

    failing_key = ProgramKey("cute", "92" * 32, "failing_cute")
    failing_exe = _FakeCuTeExecutable(fail_load=RuntimeError("simulated CUDA OOM"))
    failing_prog = CompiledCuTeProgram(failing_exe, failing_key)
    with compile_plan.retain_compiled_programs() as retained:
        with pytest.raises(RuntimeError, match="simulated CUDA OOM"):
            load_programs(failing_prog)
        assert failing_exe._default_executor is None
        assert id(failing_prog) not in retained.owners

    # Also verify synthetic stub carriers created via object.__new__(CompiledCuTeProgram)
    # without ``_executable`` do not recurse into CompiledCuTeProgram.__getattr__.
    stub_key = ProgramKey("cute", "94" * 32, "stub_without_executable")
    stub_prog = object.__new__(CompiledCuTeProgram)
    stub_prog.__b12x_programs__ = (stub_key,)
    with compile_plan.retain_compiled_programs() as retained:
        assert load_programs(stub_prog) is stub_prog
        assert compile_plan._RESIDENT_PROGRAMS.get(stub_key) is stub_prog
        assert (
            compile_plan.unloaded_retained_programs(
                retained, programs=(stub_key,), require_resident=True
            )
            == ()
        )

    # Also verify load_materialized_programs walks dataclass fields to preload CuTe.
    dc_key = ProgramKey("cute", "93" * 32, "dc_cute")
    dc_exe = _FakeCuTeExecutable()
    dc_prog = CompiledCuTeProgram(dc_exe, dc_key)

    @dataclass
    class _DcHolder:
        prog: object

    load_materialized_programs(_DcHolder(dc_prog))
    assert dc_exe._default_executor is not None
    assert dc_exe.to_calls == [(None, True)]


_CUDA_STREAM_GATE_PROBE = textwrap.dedent(
    """
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Float32
    from cutlass.cute.runtime import from_dlpack
    import torch

    from b12x._lib import compiler
    from b12x._lib.compile_plan import load_programs
    from b12x.preparation import _measurement


    class _SmemProbe:
        @cute.jit
        def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
            # 64 KiB dynamic SMEM forces cuKernelSetAttribute during cuda_load_to_device().
            self.kernel(out).launch(
                grid=(1, 1, 1), block=(32, 1, 1), smem=65536, stream=stream
            )

        @cute.kernel
        def kernel(self, out: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == 0:
                out[0] = Float32(42.0)


    def _run_case(label: str, *, reload_from_disk: bool) -> None:
        out = torch.zeros(1, device="cuda", dtype=torch.float32)
        out_dl = from_dlpack(out, assumed_align=16)
        stream = torch.cuda.current_stream()
        cu_stream = cuda.CUstream(stream.cuda_stream)
        spec = compiler.KernelCompileSpec.from_facts(
            "test.cute_preload_stream_gate_probe", 1, 65536
        )
        if reload_from_disk:
            compiler.clear_compile_cache()
        prog = compiler.compile(_SmemProbe(), out_dl, cu_stream, compile_spec=spec)
        assert prog._executable._default_executor is None, label
        load_programs(prog)
        assert prog._executable._default_executor is not None, label
        assert prog._executable.jit_module is not None, label

        gate = _measurement._StreamGate()
        try:
            # First ever kernel invocation runs strictly inside _StreamGate.hold(stream).
            with gate.hold(stream):
                compiler.run_compiled(prog, (out_dl, cu_stream))
            torch.cuda.synchronize()
            assert out.item() == 42.0, (label, out.item())
        finally:
            gate.close()


    _run_case("fresh_compile", reload_from_disk=False)
    _run_case("disk_reload", reload_from_disk=True)
    print("released", flush=True)
    """
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_cute_kernel_preloaded_before_stream_gate_does_not_deadlock(tmp_path):
    """Real CUDA subprocess test: preloaded CuTe kernel runs first time inside _StreamGate."""
    script = tmp_path / "cute_stream_gate_probe.py"
    script.write_text(_CUDA_STREAM_GATE_PROBE, encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_MODULE_LOADING"] = "LAZY"
    env["B12X_COMPILE_CACHE_DIR"] = str(tmp_path / "compile_cache")
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "preloaded CuTe kernel deadlocked inside _StreamGate under CUDA_MODULE_LOADING=LAZY"
        )
    assert result.returncode == 0 and "released" in result.stdout, result.stderr[-2000:]


def test_evict_planning_artifacts_does_not_record_cached_compiled_cute_programs(
    monkeypatch,
):
    """evict_planning_artifacts must not trigger CompiledCuTeProgram.__getattr__ into active scopes."""
    from b12x._lib import program_cache

    key = ProgramKey("cute", "test.cached_cute_no_record", "k1")
    fake = _FakeCuTeExecutable()
    prog = CompiledCuTeProgram(fake, key)
    mapping_cache: dict[object, object] = {("entry",): prog}
    monkeypatch.setattr(
        program_cache,
        "_MAPPING_CACHES",
        [(mapping_cache, (), None)],
    )
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())

    with (
        compile_plan.retain_compiled_programs() as retained,
        compile_plan.observe_programs() as used,
    ):
        removed = compile_plan.evict_planning_artifacts()

    assert removed == 0
    assert key not in used
    assert id(prog) not in retained.owners
    assert compile_plan.unloaded_retained_programs(retained, programs=used) == ()


def test_run_compiled_populates_underlying_executable_default_executor_without_cycle():
    """run_compiled must set _default_executor on _executable so _cute_needs_device_load clears and GC frees it."""
    key = ProgramKey("cute", "test.run_compiled_exec_default", "k2")
    fake = _FakeCuTeExecutable(retain_owner_on_executor=True)
    prog = CompiledCuTeProgram(fake, key)
    ref = weakref.ref(fake)

    assert compile_plan._cute_needs_device_load(prog) is True
    out = compiler.run_compiled(prog, (1, 2))
    assert out == (1, 1, 2)
    assert "_default_executor" not in prog.__dict__
    assert fake._default_executor is not None
    assert compile_plan._cute_needs_device_load(prog) is False
    assert fake.to_calls == [(None, True)]

    gc.disable()
    try:
        del prog, fake
        assert ref() is None
    finally:
        gc.enable()


def test_prepare_fused_post_engram_mix_blocks4_preloads_compiled_program(monkeypatch):
    """prepare_fused_post_engram_mix_blocks4 must eagerly preload its CuTe program before returning."""
    from contextlib import nullcontext
    from b12x.norm.hyperconnection import _preparation as hc_prep

    key = ProgramKey("cute", "norm.hyperconnection.cute", "fused_post_engram_preload")
    fake = _FakeCuTeExecutable()
    prog = CompiledCuTeProgram(fake, key)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        hc_prep,
        "compile_fused_post_engram_mix_blocks4",
        lambda *_a, **_k: prog,
    )

    invoke = hc_prep.prepare_fused_post_engram_mix_blocks4(
        hidden_size=2048,
        has_mask=True,
        device=torch.device("cuda", 0),
        eps=1e-6,
        streams=4,
    )
    assert callable(invoke)
    assert fake._default_executor is not None
    assert compile_plan._cute_needs_device_load(prog) is False
    assert len(fake.to_calls) == 1
