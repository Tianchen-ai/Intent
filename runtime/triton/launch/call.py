from contextlib import contextmanager
import hashlib
import os
import json
from threading import RLock
from time import perf_counter
import torch
try:
    import triton
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    raise RuntimeError("Triton backend requires triton; install the Triton package matching your CUDA PyTorch environment.") from exc
from runtime.block.binding.grid import accepts, grid
from runtime.kir.binding.completion import PreparedLaunch
from runtime.kir.cache.disk import get_autotune, put_autotune
from runtime.triton.cache.source import load_with_path


@contextmanager
def _scoped_triton_allocator(device):
    from triton.runtime import _allocation

    token = _allocation._allocator.set(
        lambda size, align, stream: torch.empty(size, dtype=torch.int8, device=device)
    )
    try:
        yield
    finally:
        _allocation._allocator.reset(token)


class Artifact:
    def __init__(self, data):
        if data["version"] != 2:
            raise ValueError("unsupported Intent Triton ABI version")
        self.data = data
        self.kernel, self.source_path = load_with_path(data["source"], data["entry"])
        pre = data.get("pre_stage")
        self.pre_kernel = (
            load_with_path(data["source"], pre["entry"])[0] if pre else None
        )
        self.compiled = {}
        self.winners = {}
        self._sha256 = None
        self._dev_arch = {}
        self.lock = RLock()

    def sha256(self):
        if self._sha256 is None:
            raw = getattr(self, "emitted", None)
            if not isinstance(raw, bytes):
                raw = (
                    raw.encode("utf-8")
                    if isinstance(raw, str)
                    else json.dumps(self.data, sort_keys=True).encode("utf-8")
                )
            self._sha256 = hashlib.sha256(raw).hexdigest()
        return self._sha256

    def device_arch(self, device):
        if device not in self._dev_arch:
            p = torch.cuda.get_device_properties(device)
            self._dev_arch[device] = {
                "name": torch.cuda.get_device_name(device),
                "sm": p.major * 10 + p.minor,
                "sm_count": p.multi_processor_count,
            }
        return self._dev_arch[device]

    def accepts(self, shape):
        return accepts(self.data["guard"], shape)

    def bind(self, values, outputs, device, shape, key):
        m, n = shape
        return Prepared(self, values, outputs, device, m, n)


_WS_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}


class Prepared(PreparedLaunch):
    def __init__(self, artifact, values, outputs, device, m, n):
        self.artifact, self.values, self.outputs = artifact, values, outputs
        self.device, self.m, self.n = device, m, n
        self.pre_stage = artifact.data.get("pre_stage")
        self.library_gemm = bool(artifact.data.get("library_gemm"))
        self.workspace = None
        self.pre_flat = None
        if self.pre_stage:
            ws = self.pre_stage["workspace"]
            self.workspace = torch.empty(
                tuple(ws["shape"]), dtype=_WS_DTYPES[ws["dtype"]], device=device
            )
            self.pre_flat = (
                *(values[i] for i in self.pre_stage["arg_slots"]),
                self.workspace,
            )
        self.flat = self.flatten(values)
        if not artifact.accepts((m, n)):
            raise ValueError("width lies outside the compiled shape class")
        self.rows = artifact.data["rows"]
        if not self.rows:
            raise ValueError("no row satisfies the bound width")
        self.launchers = {}
        self.pre_launcher = None
        self.builds = []
        self.timings = {r["id"]: [] for r in self.rows}
        self.ready = False
        self._compiled_mode = None
        self.row = self.rows[0] if len(self.rows) == 1 else None

    def flatten(self, values, workspace=None):
        ws = self.workspace if workspace is None else workspace
        if self.artifact.data.get("matrix_views") or self.artifact.data.get("direct_views"):
            if ws is not None:
                return (*values, ws)
            return tuple(values)
        args = []
        inner_is_list = isinstance(self.artifact.data["domain"]["inner"], list)
        for value in values:
            args.append(value)
            if isinstance(value, torch.Tensor):
                if inner_is_list:
                    if value.ndim > 1:
                        args.extend(value.shape)
                elif value.ndim > 2:
                    args.extend(value.shape[:-1])
                args.extend(value.stride())
        return (*args, self.m, self.n)

    def _compile_key(self):
        return (
            self.device,
            self.m,
            self.n,
            tuple(
                (a.dtype, tuple(a.stride()), a.data_ptr() % 16 == 0)
                if isinstance(a, torch.Tensor)
                else (type(a), a if isinstance(a, int) else None)
                for a in self.flat
            ),
        )

    def compile(self, *, only_row_id=None):
        first = only_row_id is None and os.environ.get("INTENT_AUTOTUNE") == "0"
        mode = "first" if first else only_row_id
        if self.ready and (self._compiled_mode in (None, mode) or only_row_id in self.launchers):
            return
        base_key = self._compile_key()
        full_key = (base_key, None)
        req_key = (base_key, mode)
        with self.artifact.lock:
            cached = self.artifact.compiled.get(full_key) or self.artifact.compiled.get(req_key)
        if cached is not None:
            self.rows, self.launchers, self.builds, self.pre_launcher, mode = cached
            if len(self.rows) == 1:
                self.row = self.rows[0]
            self._compiled_mode = mode
            self.ready = True
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot compile an IntentDSL Triton kernel during CUDA Graph capture; "
                "call prepare() or warmup() before capture"
            )
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device), self.artifact.lock:
            cached = self.artifact.compiled.get(full_key) or self.artifact.compiled.get(req_key)
            if cached is not None:
                self.rows, self.launchers, self.builds, self.pre_launcher, mode = cached
                if len(self.rows) == 1:
                    self.row = self.rows[0]
                self._compiled_mode = mode
                self.ready = True
                return
            builds = []
            launchers = {}
            pre_launcher = self.pre_launcher
            if self.pre_stage is not None and pre_launcher is None:
                pg = tuple(self.pre_stage["grid"])
                pre_start = perf_counter()
                pre_native = self.artifact.pre_kernel.warmup(
                    *self.pre_flat,
                    ROWS=self.pre_stage["rows"],
                    WIDTH=self.pre_stage["width"],
                    grid=pg,
                    enable_fp_fusion=self.pre_stage.get("enable_fp_fusion", False),
                    **self.pre_stage["native"],
                )
                pre_launcher = pre_native[pg]
                builds.append(
                    {
                        "id": "pre_stage",
                        "milliseconds": (perf_counter() - pre_start) * 1000,
                        "native_hash": pre_native.hash,
                    }
                )
            all_rows = self.artifact.data["rows"]
            if self.library_gemm:
                entry = (list(all_rows), dict(launchers), list(builds), pre_launcher, None)
                self.artifact.compiled[full_key] = entry
                self.rows, self.launchers, self.builds, self.pre_launcher, self._compiled_mode = entry
                if len(self.rows) == 1:
                    self.row = self.rows[0]
                self.ready = True
                return
            target_rows = (
                [r for r in all_rows if r["id"] == only_row_id]
                if only_row_id is not None
                else all_rows
            )
            failures = {}
            valid_rows = []
            for r in target_rows:
                start = perf_counter()
                try:
                    g = grid(self.artifact.data["grid"], (self.m, self.n), r)
                    native = self.artifact.kernel.warmup(
                        *self.flat,
                        ROWS=r["rows"],
                        WIDTH=r["width"],
                        grid=g,
                        enable_fp_fusion=self.artifact.data.get("enable_fp_fusion", False),
                        **r["native"],
                    )
                    launchers[r["id"]] = native[g]
                except triton.runtime.errors.OutOfResources as exc:
                    failures[r["id"]] = str(exc)
                    continue
                builds.append(
                    {
                        "id": r["id"],
                        "milliseconds": (perf_counter() - start) * 1000,
                        "native_hash": native.hash,
                    }
                )
                valid_rows.append(r)
                if first:
                    break
            if not valid_rows:
                if only_row_id is not None:
                    # Fallback to full candidate set if persisted row exceeded resources
                    return self.compile(only_row_id=None)
                raise RuntimeError(f"Triton native compilation failed: {failures}")
            entry = (
                list(valid_rows if only_row_id is None else all_rows),
                dict(launchers),
                list(builds),
                pre_launcher,
                mode,
            )
            self.artifact.compiled[req_key] = entry
            self.rows, self.launchers, self.builds, self.pre_launcher, self._compiled_mode = entry
            if len(self.rows) == 1:
                self.row = self.rows[0]
        self.ready = True

    def compilation_report(self):
        self.compile(only_row_id=None)
        return {"candidate_count": len(self.rows), "rows": list(self.builds)}

    def _invoke(self, row, args, workspace=None):
        ws = self.workspace if workspace is None else workspace
        if self.pre_stage is not None:
            pre_args = (
                *(args[i] for i in self.pre_stage["arg_slots"]),
                ws,
            )
            self.pre_launcher(
                *pre_args, self.pre_stage["rows"], self.pre_stage["width"]
            )
        if self.library_gemm:
            torch.matmul(
                args[self.pre_stage["lhs_slot"]],
                ws,
                out=args[self.pre_stage["out_slot"]],
            )
            return
        self.launchers[row["id"]](*args, row["rows"], row["width"])

    def launch_bound(self, values):
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device):
            if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.row)):
                return
            ws = None
            if self.pre_stage is not None:
                ws_spec = self.pre_stage["workspace"]
                ws = torch.empty(
                    tuple(ws_spec["shape"]),
                    dtype=_WS_DTYPES[ws_spec["dtype"]],
                    device=self.device,
                )
            flat = self.flatten(values, workspace=ws)
            self._invoke(self.row, flat, workspace=ws)
            stream = torch.cuda.current_stream(self.device)
            for value in values:
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
            if ws is not None:
                ws.record_stream(stream)

    def _autotune_payload(self):
        return {
            "schema": 1,
            "exit": "triton",
            "artifact_sha256": self.artifact.sha256(),
            "device_arch": self.artifact.device_arch(self.device),
            "layout_guard": [
                self.m,
                self.n,
                [
                    [str(v.dtype), list(v.stride()), (v.data_ptr() & 15) == 0]
                    for v in self.values
                    if isinstance(v, torch.Tensor)
                ],
            ],
        }

    def enqueue(self):
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device):
            if self.row is None and os.environ.get("INTENT_AUTOTUNE") == "0":
                self.compile()
                # A native resource limit can filter the first emitted row.
                self.row = next(r for r in self.rows if self.library_gemm or r["id"] in self.launchers)
            if self.row is not None:
                self.compile(only_row_id=self.row["id"])
            else:
                key = (
                    self.device,
                    self.m,
                    self.n,
                    tuple(
                        (v.dtype, tuple(v.stride()), (v.data_ptr() & 15) == 0)
                        for v in self.values
                        if isinstance(v, torch.Tensor)
                    ),
                )
                with self.artifact.lock:
                    mem_hit = self.artifact.winners.get(key)
                if mem_hit is not None:
                    best, times = mem_hit
                    self.compile(only_row_id=best["id"])
                    self.row, self.timings = best, times
                else:
                    payload = self._autotune_payload()
                    disk_hit = get_autotune(payload)
                    if disk_hit is not None:
                        winner_id, times = disk_hit
                        self.compile(only_row_id=winner_id)
                        best = next(
                            (r for r in self.artifact.data["rows"] if r["id"] == winner_id),
                            None,
                        )
                        if best is not None and (
                            winner_id in self.launchers or self.library_gemm
                        ):
                            with self.artifact.lock:
                                self.artifact.winners[key] = (best, times)
                            self.row, self.timings = best, times
                    if self.row is None:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError(
                                "Cannot autotune an IntentDSL Triton kernel during CUDA Graph capture; "
                                "call warmup() before capture"
                            )
                        self.compile(only_row_id=None)
                        if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.rows[0])):
                            return
                        with self.artifact.lock:
                            if key not in self.artifact.winners:
                                from runtime.kir.binding.trials import (
                                    TrialBindings,
                                    cuda_event_trials,
                                    cuda_trials,
                                )
                                from statistics import median

                                shadow = TrialBindings(self.values, self.artifact.data["abi"])
                                trial = self.flatten(shadow.values)
                                stream = torch.cuda.current_stream(self.device)
                                times = {}
                                for r in self.rows:

                                    def invoke():
                                        self._invoke(r, trial)

                                    if shadow.restores:
                                        times[r["id"]] = cuda_trials(shadow, stream, invoke)
                                    else:
                                        times[r["id"]] = cuda_event_trials(stream, invoke)
                                best = min(self.rows, key=lambda r: median(times[r["id"]]))
                                self.artifact.winners[key] = (best, times)
                                put_autotune(payload, best["id"], times)
                            self.row, self.timings = self.artifact.winners[key]
            if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.row)):
                return
            self._invoke(self.row, self.flat)
            stream = torch.cuda.current_stream(self.device)
            for value in self.values:
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
            if self.workspace is not None:
                self.workspace.record_stream(stream)

    def bind_row(self, row_id):
        from copy import copy

        self.compile(only_row_id=row_id)
        row = copy(self)
        row._forced = True
        row.row = next((r for r in self.artifact.data["rows"] if r["id"] == row_id), None)
        if row.row is None:
            raise ValueError("unknown Triton row")
        return row

    def tuning_report(self):
        from runtime.kir.binding.selection import selection

        return selection(
            self, self.row["id"] if self.row else None, self.timings
        )

    def result(self):
        return self.outputs[0] if len(self.outputs) == 1 else tuple(self.outputs)
