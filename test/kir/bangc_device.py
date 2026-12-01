"""Run one emitted BANG C row directly through CNCC and CNRT."""
import ctypes as C
from pathlib import Path
import tempfile
import os
import subprocess
import numpy as np


def run(package, arrays):
    sdk=Path(os.environ.get("NEUWARE_HOME","/usr/local/neuware"))
    cnrt=C.CDLL(str(sdk/"lib64/libcnrt.so"),mode=C.RTLD_GLOBAL)
    def checked(status):
        if status: raise RuntimeError(f"CNRT status {status}")
    checked(cnrt.cnrtSetDevice(0))
    row=package["rows"][0]
    opts=[f"-DINTENT_TILE_{key}={row[name]}" for key,name in
          (("R","rows"),("W","width"),("P","pitch"),("BYTES","bytes"))]
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/"kernel.mlu"
        lib=Path(tmp)/"kernel.so"
        src.write_text(package["source"])
        subprocess.run([str(sdk/"bin/cncc"),"--neuware-path="+str(sdk),"--bang-mlu-arch=mtp_372",
                        "-std=c++14","-O2","-ffp-contract="+package.get("fp_contract","off"),
                        "-shared","-fPIC",*opts,str(src),"-o",str(lib),"-L"+str(sdk/"lib64"),"-lcnrt"],check=True)
        fn=C.CDLL(str(lib)).intent_enqueue
        pointers=[]
        args=[]
        queue=C.c_void_p()
        checked(cnrt.cnrtQueueCreate(C.byref(queue)))
        try:
            for a in arrays:
                assert a.flags.c_contiguous
                p=C.c_void_p()
                checked(cnrt.cnrtMalloc(C.byref(p),C.c_size_t(a.nbytes)))
                pointers.append(p)
                checked(cnrt.cnrtMemcpy(p,C.c_void_p(a.ctypes.data),C.c_size_t(a.nbytes),0))
                args.extend([p,*map(C.c_int64,a.shape),*[C.c_int64(s//a.itemsize) for s in a.strides]])
            domain=package["domain"]
            shape=arrays[domain["slot"]].shape
            outer=int(np.prod([shape[i] for i in domain["outer"]]))
            checked(fn(*args,C.c_int64(outer),C.c_int64(shape[domain["inner"]]),
                       C.c_int64(package["grid"][0]),C.c_int(row["tasks"]),queue))
            checked(cnrt.cnrtQueueSync(queue))
            for p,a,d in zip(pointers,arrays,package["abi"]):
                if d["direction"]=="Out":
                    checked(cnrt.cnrtMemcpy(C.c_void_p(a.ctypes.data),p,C.c_size_t(a.nbytes),2))
        finally:
            for p in pointers:cnrt.cnrtFree(p)
            cnrt.cnrtQueueDestroy(queue)
