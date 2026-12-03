!r = memref<120x64xf16>
!k = memref<240x64xf16>
!o = memref<120x64xf32>
!h = tensor<?xf16>
!f = tensor<?xf32>
#rows = array<i64: 120, 64>
#keys = array<i64: 240, 64>
#strides = array<i64: 64, 1>
func.func @weighted(%q: !r {cpu.shape=#rows,cpu.strides=#strides},
                    %k: !k {cpu.shape=#keys,cpu.strides=#strides},
                    %dy: !r {cpu.shape=#rows,cpu.strides=#strides},
                    %v: !k {cpu.shape=#keys,cpu.strides=#strides},
                    %out: !o {cpu.shape=#rows,cpu.strides=#strides})
    attributes {kir.domain_arg = 4 : i64, kir.abi = "[{\22name\22:\22q\22,\22dims\22:[120,64],\22dtype\22:\22f16\22,\22direction\22:\22In\22},{\22name\22:\22k\22,\22dims\22:[240,64],\22dtype\22:\22f16\22,\22direction\22:\22In\22},{\22name\22:\22dy\22,\22dims\22:[120,64],\22dtype\22:\22f16\22,\22direction\22:\22In\22},{\22name\22:\22v\22,\22dims\22:[240,64],\22dtype\22:\22f16\22,\22direction\22:\22In\22},{\22name\22:\22out\22,\22dims\22:[120,64],\22dtype\22:\22f32\22,\22direction\22:\22Out\22}]"} {
  "cpu.owner_space"(%out) <{axes = array<i64: 0>}> ({
  ^bb0(%row: index):
    %lo = arith.constant 0 : index
    %hi = arith.constant 240 : index
    %step = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    %init = "cpu.lane_splat"(%zero,%out) <{axis = 1 : i64}> : (f32,!o) -> !f
    %qr = "cpu.slice_read"(%q,%row) <{axis = 1 : i64}> : (!r,index) -> !h
    %dr = "cpu.slice_read"(%dy,%row) <{axis = 1 : i64}> : (!r,index) -> !h
    %qf = arith.extf %qr : !h to !f
    %df = arith.extf %dr : !h to !f
    %result = scf.for %i = %lo to %hi step %step iter_args(%acc = %init) -> (!f) {
      %key = "cpu.slice_read"(%k,%i) <{axis = 1 : i64}> : (!k,index) -> !h
      %val = "cpu.slice_read"(%v,%i) <{axis = 1 : i64}> : (!k,index) -> !h
      %kf = arith.extf %key : !h to !f
      %vf = arith.extf %val : !h to !f
      %qk = arith.mulf %qf, %kf : !f
      %dv = arith.mulf %df, %vf : !f
      %a = "cpu.lane_sum"(%qk) {fastmath = #arith.fastmath<reassoc>} : (!f) -> f32
      %b = "cpu.lane_sum"(%dv) {fastmath = #arith.fastmath<reassoc>} : (!f) -> f32
      %sum = arith.addf %a, %b : f32
      %rounded = arith.truncf %sum : f32 to f16
      %weight = arith.extf %rounded : f16 to f32
      %lanes = "cpu.lane_splat"(%weight,%out) <{axis = 1 : i64}> : (f32,!o) -> !f
      %product = arith.mulf %kf, %lanes : !f
      %next = arith.addf %acc, %product fastmath<reassoc> : !f
      scf.yield %next : !f
    } {kir.reassociate}
    "cpu.slice_write"(%result,%out,%row) <{axis = 1 : i64}> : (!f,!o,index) -> ()
    "cpu.end"() : () -> ()
  }) : (!o) -> ()
  return
}
