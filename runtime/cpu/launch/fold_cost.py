"""Cost a shared tile versus recomputation, including partial output traffic."""
import math


def select_schedule(heads, q, k, d, workers, dots, shared, outputs, causal, l2):
    # MKL's LP64 interface takes int dimensions.
    if max(q,k,d) >= 2**31 or not l2: return None
    nq=sum(o[0]==0 for o in outputs)
    weights=len({o[3] for o in outputs})
    area=q*k*(.5 if causal and q==k else 1.)
    base=area*2*d*(dots+len(outputs)+shared)/min(heads*max(q,k),workers)
    candidates=[]
    for m in (32,64,128,256):
        for n in (32,64,128,256,512):
            if m>q or n>k: continue
            work=m*n*(4*dots+2*weights) + 2*d*(m+n)
            if work>l2: continue
            # A tile intersecting the diagonal still executes dense GEMMs.
            cells=area+(q*max(m,n)/2 if causal else 0)
            tiles=math.ceil(q/m)*math.ceil(k/n)*cells/(q*k)
            for order in ("q_outer","kv_private","kv_atomic"):
                parts=(1 if order=="q_outer" else
                       min(math.ceil(workers/heads), math.ceil(k/n)))
                team=min(workers,heads*parts)
                # Roofline proxy in FP32 operations. Each private partial has
                # one store and one merge read. Atomic updates share cache lines.
                extra=(8*(parts-1)*q*d*nq if order=="kv_private" else
                       64*tiles*m*d*nq if order=="kv_atomic" else 0)
                cost=(2*d*cells*(dots+len(outputs))+tiles*(m+n)*d*2+
                      extra*8)/team
                candidates.append((cost,order,m,n,parts))
    if not candidates: return None
    # Prefer row ownership on equal cost when a worker owns a whole plane.
    cost,order,m,n,parts=min(candidates,key=lambda x:(x[0],x[1]!="q_outer"))
    if cost>=base: return None
    return dict(order=order,m=m,n=n,parts=parts,planes=heads,q=q,k=k,d=d,
                workers=workers,causal=causal,gemms=dots+len(outputs),
                recompute_cost=base,shared_cost=cost)
