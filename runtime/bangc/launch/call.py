import hashlib
import json
import os
from statistics import median
from threading import RLock
import torch
from runtime.bangc.cache.native import Native
from runtime.block.binding.grid import accepts, grid
from runtime.kir.binding.completion import PreparedLaunch
from runtime.kir.cache.disk import get_autotune, put_autotune


class Artifact:
    def __init__(self, data):
        if data["version"] != 2 or not data["rows"]:
            raise ValueError("unsupported BANG C artifact")
        self.data = data
        self.variants = {}
        self.winners = {}
        self._sha256 = None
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

    def accepts(self, shape):
        return accepts(self.data["guard"], shape)

    def bind(self, values, outputs, device, shape, key):
        m, n = shape
        return Call(self, values, outputs, device, (m, n))


class Call(PreparedLaunch):
    def __init__(self, artifact, values, outputs, device, shape):
        self.artifact, self.values, self.outputs, self.device, self.shape = (
            artifact,
            tuple(values),
            outputs,
            device,
            shape,
        )
        self.arguments = self._args(self.values)
        self.grid_sizes = {
            r["id"]: grid(artifact.data["grid"], shape, r)[0]
            for r in artifact.data["rows"]
        }
        self._has_work = any(self.grid_sizes.values())
        self._tensors = tuple(v for v in self.values if isinstance(v, torch.Tensor))
        self._dev_idx = (
            torch.device(self.device).index
            if isinstance(self.device, (str, torch.device))
            else None
        )
        self._fast_fn = None
        self._fast_prefix = None
        self.records = []
        self._compiled_all = False
        self.timings = {}
        self.selected = None

    def _bind_fast(self, row):
        self.selected = row
        rid = row["id"]
        self._fast_fn = self.artifact.variants[rid].launch
        self._fast_prefix = (
            *self.arguments,
            *self.shape,
            self.grid_sizes[rid],
            row["tasks"],
        )

    def compile(self, *, only_row_id=None):
        a = self.artifact
        if only_row_id is None and os.environ.get("INTENT_AUTOTUNE") == "0":
            only_row_id = a.data["rows"][0]["id"]
        if self._compiled_all or (only_row_id is not None and only_row_id in a.variants):
            if len(a.data["rows"]) == 1 and self.selected is None:
                self.timings = {a.data["rows"][0]["id"]: []}
                self._bind_fast(a.data["rows"][0])
            return
        with a.lock:
            rows = (
                [r for r in a.data["rows"] if r["id"] == only_row_id]
                if only_row_id is not None
                else a.data["rows"]
            )
            report = []
            for row in rows:
                i = row["id"]
                mem_hit = i in a.variants
                if not mem_hit:
                    a.variants[i] = Native(
                        a.data["source"],
                        row,
                        a.data["abi"],
                        cnnl=bool(a.data.get("cnnl")),
                        fp_contract=a.data.get("fp_contract", "off"),
                    )
                disk_or_mem_hit = mem_hit or getattr(a.variants[i], "cache_hit", False)
                report.append(
                    dict(
                        row=i,
                        seconds=0 if mem_hit else a.variants[i].seconds,
                        cache_hit=disk_or_mem_hit,
                    )
                )
            if only_row_id is None:
                self.records = report
                self._compiled_all = True
            elif not self.records:
                self.records = report
            if len(a.data["rows"]) == 1 and self.selected is None:
                self.timings = {a.data["rows"][0]["id"]: []}
                self._bind_fast(a.data["rows"][0])

    def compilation_report(self):
        self.compile(only_row_id=None)
        return dict(candidate_count=len(self.artifact.data["rows"]), rows=self.records)

    def _args(self, values):
        args = []
        for v in values:
            if isinstance(v, torch.Tensor):
                args.extend((v.data_ptr(), *v.shape, *v.stride()))
            else:
                args.append(v)
        return args

    def _enqueue(self, row, args, stream):
        a = self.artifact
        groups = self.grid_sizes[row["id"]]
        status = a.variants[row["id"]].launch(
            *args, *self.shape, groups, row["tasks"], stream.mlu_stream
        )
        if status:
            raise RuntimeError(
                f"MLU row {row['id']} enqueue on {self.device} failed with CNRT status {status}"
            )

    def _enqueue_fast(self):
        prev = torch.mlu.current_device() if self._dev_idx is not None else None
        switched = prev is not None and prev != self._dev_idx
        if switched:
            torch.mlu.set_device(self._dev_idx)
        try:
            stream = torch.mlu.current_stream(self.device)
            status = self._fast_fn(*self._fast_prefix, stream.mlu_stream)
            if status:
                raise RuntimeError(
                    f"MLU row {self.selected['id']} enqueue on {self.device} failed with CNRT status {status}"
                )
            for v in self._tensors:
                v.record_stream(stream)
        finally:
            if switched:
                torch.mlu.set_device(prev)

    def launch_bound(self, values):
        if not self._has_work:
            return
        prev = torch.mlu.current_device() if self._dev_idx is not None else None
        switched = prev is not None and prev != self._dev_idx
        if switched:
            torch.mlu.set_device(self._dev_idx)
        try:
            stream = torch.mlu.current_stream(self.device)
            rid = self.selected["id"]
            c_args = self._args(values)
            status = self._fast_fn(
                *c_args,
                *self.shape,
                self.grid_sizes[rid],
                self.selected["tasks"],
                stream.mlu_stream,
            )
            if status:
                raise RuntimeError(
                    f"MLU row {rid} enqueue on {self.device} failed with CNRT status {status}"
                )
            for v in values:
                if isinstance(v, torch.Tensor):
                    v.record_stream(stream)
        finally:
            if switched:
                torch.mlu.set_device(prev)

    def _autotune_payload(self, dev_idx):
        from runtime.bangc.binding.target import facts

        return {
            "schema": 1,
            "exit": "bangc",
            "artifact_sha256": self.artifact.sha256(),
            "device_arch": facts(dev_idx),
            "layout_guard": [
                list(self.shape),
                [[str(v.dtype), list(v.stride())] for v in self._tensors],
            ],
        }

    def enqueue(self):
        if self._fast_fn is not None:
            if not self._has_work:
                return
            self._enqueue_fast()
            return
        a = self.artifact
        rows = a.data["rows"]
        if len(rows) == 1 or os.environ.get("INTENT_AUTOTUNE") == "0":
            self.compile(only_row_id=rows[0]["id"])
            if self.selected is None:
                self._bind_fast(rows[0])
            if not self._has_work:
                return
            self._enqueue_fast()
            return
        if not self._has_work:
            return
        with torch.mlu.device(self.device):
            stream = torch.mlu.current_stream(self.device)
            if self.selected is None:
                dev_idx = (
                    self._dev_idx
                    if self._dev_idx is not None
                    else torch.mlu.current_device()
                )
                key = (
                    (getattr(self.device, "type", "mlu"), dev_idx),
                    self.shape,
                    tuple((v.dtype, tuple(v.stride())) for v in self._tensors),
                )
                with a.lock:
                    mem_hit = a.winners.get(key)
                if mem_hit is not None:
                    winner, self.timings = mem_hit
                    self.compile(only_row_id=winner["id"])
                    self._bind_fast(winner)
                else:
                    payload = self._autotune_payload(dev_idx)
                    disk_hit = get_autotune(payload)
                    if disk_hit is not None:
                        winner_id, times = disk_hit
                        winner = next(
                            (r for r in rows if r["id"] == winner_id), None
                        )
                        if winner is not None:
                            self.compile(only_row_id=winner_id)
                            with a.lock:
                                a.winners[key] = (winner, times)
                            self.timings = times
                            self._bind_fast(winner)
                    if self.selected is None:
                        self.compile(only_row_id=None)
                        with a.lock:
                            if key not in a.winners:
                                durations = {row["id"]: [] for row in rows}
                                from runtime.kir.binding.trials import (
                                    TrialBindings,
                                    flush_l2,
                                )

                                trials = TrialBindings(self.values, a.data["abi"])
                                args = self._args(trials.values)
                                for row in rows:
                                    trials.reset()
                                    self._enqueue(row, args, stream)
                                for _ in range(3):
                                    for row in rows:
                                        before, after = (
                                            torch.mlu.Event(enable_timing=True),
                                            torch.mlu.Event(enable_timing=True),
                                        )
                                        trials.reset()
                                        flush_l2(stream)
                                        before.record(stream)
                                        self._enqueue(row, args, stream)
                                        after.record(stream)
                                        after.synchronize()
                                        durations[row["id"]].append(
                                            before.hardware_time(after)
                                        )
                                winner = min(
                                    rows, key=lambda r: median(durations[r["id"]])
                                )
                                a.winners[key] = (winner, durations)
                                put_autotune(payload, winner["id"], durations)
                            winner, self.timings = a.winners[key]
                            self._bind_fast(winner)
            self._enqueue(self.selected, self.arguments, stream)
            for v in self._tensors:
                v.record_stream(stream)

    def bind_row(self, row_id):
        from copy import copy

        self.compile(only_row_id=row_id)
        row = copy(self)
        row._forced = True
        sel = next((r for r in row.artifact.data["rows"] if r["id"] == row_id), None)
        if sel is None:
            raise ValueError("unknown BANG C row")
        row._bind_fast(sel)
        return row

    def tuning_report(self):
        from runtime.kir.binding.selection import selection

        return selection(
            self,
            self.selected["id"] if self.selected else None,
            self.timings,
        )

    def result(self):
        return self.outputs[0] if len(self.outputs) == 1 else tuple(self.outputs)
