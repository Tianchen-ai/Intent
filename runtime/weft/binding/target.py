from runtime.cpu.launch.completion import submit
from runtime.cpu.binding.profile import cpu_records, machine_profile
from runtime.kir.binding.provenance import dist_info
import os
from functools import lru_cache
from runtime.weft.launch.native import Artifact


def _weft_sdk():
    try:
        import weft_core
        from weft_core import compiler
        from weft_core.cpu import target
        from weft_core.target import native_capabilities
    except ImportError as exc:
        if (exc.name or "").split(".")[0] not in ("weft_core", "triton_weft"):
            raise
        raise RuntimeError(
            "Weft backend requires the native Weft SDK; install a matching weft-core "
            "wheel with CPU target discovery and compile_weftir."
        ) from exc
    return weft_core, compiler, target, native_capabilities


@lru_cache(maxsize=4)
def _weft_provenance():
    _, wc, _, _ = _weft_sdk()

    ident = wc.identity()
    wdist = dist_info("weft-core")
    weft_entry = {
        **wdist,
        "version": str(wdist.get("version") or ident.get("version", "")),
        "abi_version": str(ident.get("version", "")),
        "compiler_abi": ident.get("compiler_abi"),
        "canonical_schema": ident.get("canonical_schema"),
    }
    tw_dist = dist_info("triton-weft")
    out = {"weft_core": weft_entry}
    if tw_dist:
        out["triton-weft"] = tw_dist
    return out


@lru_cache(maxsize=16)
def discover(scope):
    weft_core, _, target, native_capabilities = _weft_sdk()
    cpu = target("native")
    facts = native_capabilities()
    if set(facts["cpus"]) != set(scope):
        raise ValueError("Weft native discovery does not match the active CPU set")
    t = facts["target"]
    core_id = ""
    cpuinfo_isa = None
    if cpu.arch == "riscv64":
        ids = set()
        for fields in cpu_records(scope).values():
            ids.add((fields.get("mvendorid", ""), fields.get("marchid", "")))
            exts = {
                tok.strip().lower()
                for tok in fields.get("isa", "").split("_")[1:]
                if tok.strip()
            }
            cpuinfo_isa = exts if cpuinfo_isa is None else (cpuinfo_isa & exts)
        if len(ids) > 1:
            raise ValueError("choose a homogeneous CPU set for native Weft")
        if ids:
            core_id = "/".join(ids.pop())
        if cpuinfo_isa:
            present = set(cpu.march.split("_")[1:])
            bf16_exts = [
                ext
                for ext in ("zfbfmin", "zvfbfmin", "zvfbfwma")
                if ext in cpuinfo_isa and ext not in present
            ]
            if bf16_exts:
                from dataclasses import replace

                cpu = replace(cpu, march=cpu.march + "".join("_" + e for e in bf16_exts))
    weft_ver = str(facts.get("weft_version") or getattr(weft_core, "__version__", ""))
    isa = frozenset().union(
        cpuinfo_isa or (),
        *(
            facts.get(key) or ()
            for key in (
                "available_isa_extensions",
                "execution_isa_extensions",
                "isa_extensions",
            )
        ),
    )
    brg = dict(facts.get("onednn_brgemm") or {})
    if cpu.arch == "x86_64" and brg.get("f16") and brg.get("library"):
        # oneDNN can implement FP16 BRGEMM with widening AVX-512 FMAs.
        # Its effective ISA also observes ONEDNN_MAX_CPU_ISA.
        import ctypes

        library = ctypes.CDLL(brg["library"])
        isa_name = library.dnnl_cpu_isa2str
        isa_name.restype = ctypes.c_char_p
        effective = isa_name(library.dnnl_get_effective_cpu_isa())
        brg["amx_fp16"] = effective.endswith((b"_amx_fp16", b"_amx_2"))
    caps = dict(facts.get("capabilities") or {})
    bits = int(t["vector_bits"] if cpu.arch == "x86_64" else t["vlen_bits"])
    vec_regs = int(
        caps.get("vector_registers")
        or (32 if cpu.arch == "riscv64" else (32 if bits >= 512 else 16))
    )
    lmul_list = list(caps.get("legal_lmul_eighths") or ())
    max_lmul_eighths = int(max(lmul_list)) if lmul_list else (64 if cpu.arch == "riscv64" else 8)
    private_stack_bytes = int(caps.get("private_stack_bytes") or 65536)
    return (
        cpu,
        core_id,
        bits,
        vec_regs,
        max_lmul_eighths,
        private_stack_bytes,
        weft_ver,
        isa,
        brg,
        bool(facts.get("amx_bf16_vnni")),
    )



class Target:
    submit = staticmethod(submit)

    def profile(self, device, buffers):
        if str(device) != "cpu":
            raise ValueError("CPU backend requires CPU views")
        scope = tuple(sorted(os.sched_getaffinity(0)))
        workers = min(len(scope), int(os.environ.get("INTENT_CPU_THREADS", len(scope))))
        if workers < 1:
            raise ValueError("worker budget must be positive")
        return scope, workers

    def options(self, key):
        scope, self.workers = key
        self.info, core, bits, vec_regs, max_lmul_eighths, private_stack_bytes, weft_ver, isa, brg, packed_amx = discover(scope)
        prof = machine_profile(scope, self.workers, bits, self.info.arch, isa)
        prof_isa = frozenset(prof["isa_extensions"])
        ver_nums = brg.get("version") or ()
        return dict(
            **prof,
            vector_registers=vec_regs,
            max_lmul_eighths=max_lmul_eighths,
            private_stack_bytes=private_stack_bytes,
            core=core,
            zvfbfmin="zvfbfmin" in prof_isa,
            grouped_i8=self.info.arch == "x86_64" and "+avx512vnni" in self.info.march,
            avx512_vnni="avx512vnni" in prof_isa,
            avx512_fp16="avx512fp16" in prof_isa,
            amx_bf16="amx-bf16" in prof_isa,
            amx_int8="amx-int8" in prof_isa,
            weft_version=weft_ver,
            weft_amx_vnni=packed_amx,
            weft_brgemm_available=bool(brg.get("available")),
            weft_brgemm_runtime=str(brg.get("runtime", "")),
            weft_brgemm_version=".".join(str(x) for x in ver_nums),
            weft_brgemm_f32=bool(brg.get("f32")),
            weft_brgemm_f16=bool(brg.get("f16")),
            amx_fp16=bool(brg.get("amx_fp16")),
            weft_brgemm_bf16=bool(brg.get("bf16")),
            weft_brgemm_s8=bool(brg.get("s8")),
            weft_brgemm_u8s8=bool(brg.get("u8s8")),
        )

    @staticmethod
    def toolchain_provenance():
        return _weft_provenance()

    def materialize(self, data):
        return Artifact(data, self.info, self.workers)
