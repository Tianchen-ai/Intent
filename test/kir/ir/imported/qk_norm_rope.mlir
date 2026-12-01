module {
  func.func @qk_norm_rope(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d1, d3)>, kir.source = 4 : i64}, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d1, d3)>, kir.source = 5 : i64}, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d3)>, kir.source = 2 : i64}, %arg3: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d3 + 64)>, kir.source = 2 : i64}, %arg4: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d3)>, kir.source = 3 : i64}, %arg5: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d3 + 64)>, kir.source = 3 : i64}, %arg6: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4, d1, d3)>, kir.source = 0 : i64}, %arg7: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4, d1, d3 + 64)>, kir.source = 0 : i64}, %arg8: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4, d1, d3)>, kir.source = 6 : i64}, %arg9: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4, d1, d3 + 64)>, kir.source = 6 : i64}, %arg10: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 1, d1, d3)>, kir.source = 0 : i64}, %arg11: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 1, d1, d3 + 64)>, kir.source = 0 : i64}, %arg12: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 1, d1, d3)>, kir.source = 6 : i64}, %arg13: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 1, d1, d3 + 64)>, kir.source = 6 : i64}, %arg14: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 2, d1, d3)>, kir.source = 0 : i64}, %arg15: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 2, d1, d3 + 64)>, kir.source = 0 : i64}, %arg16: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 2, d1, d3)>, kir.source = 6 : i64}, %arg17: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 2, d1, d3 + 64)>, kir.source = 6 : i64}, %arg18: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 3, d1, d3)>, kir.source = 0 : i64}, %arg19: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 3, d1, d3 + 64)>, kir.source = 0 : i64}, %arg20: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 3, d1, d3)>, kir.source = 6 : i64}, %arg21: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2 * 4 + 3, d1, d3 + 64)>, kir.source = 6 : i64}, %arg22: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>, kir.source = 1 : i64}, %arg23: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3 + 64)>, kir.source = 1 : i64}, %arg24: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>, kir.source = 7 : i64}, %arg25: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3 + 64)>, kir.source = 7 : i64}, %arg26: f32 {kir.source = 8 : i64}, %arg27: f32 {kir.source = 9 : i64}) attributes {kir.abi = "[{\22name\22:\22view0\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view1\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view2\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view3\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view4\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view5\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view6\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view7\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view8\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view9\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view10\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view11\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view12\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view13\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view14\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view15\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view16\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view17\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view18\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view19\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view20\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view21\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view22\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view23\22,\22direction\22:\22In\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view24\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22view25\22,\22direction\22:\22Out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22,\22axis3\22]},{\22name\22:\22inv_d\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22},{\22name\22:\22eps\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.iteration = array<i64: 0, 0, 1, 0, 0, 2, 1, 0, -1, -1, 1, 8, -1, -1, 1, 64>, kir.public_abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,32,\22S\22,128],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,8,\22S\22,128],\22direction\22:\22In\22},{\22name\22:\22q_weight\22,\22dtype\22:\22bf16\22,\22dims\22:[128],\22direction\22:\22In\22},{\22name\22:\22k_weight\22,\22dtype\22:\22bf16\22,\22dims\22:[128],\22direction\22:\22In\22},{\22name\22:\22cos\22,\22dtype\22:\22bf16\22,\22dims\22:[\22S\22,64],\22direction\22:\22In\22},{\22name\22:\22sin\22,\22dtype\22:\22bf16\22,\22dims\22:[\22S\22,64],\22direction\22:\22In\22},{\22name\22:\22q_out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,32,\22S\22,128],\22direction\22:\22Out\22},{\22name\22:\22k_out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,8,\22S\22,128],\22direction\22:\22Out\22},{\22name\22:\22inv_d\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22},{\22name\22:\22eps\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg28: index):
      %0 = "kir.read"(%arg0, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %1 = "kir.cast"(%0) : (tensor<?xbf16>) -> tensor<?xf32>
      %2 = "kir.read"(%arg1, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %3 = "kir.cast"(%2) : (tensor<?xbf16>) -> tensor<?xf32>
      %4 = "kir.read"(%arg2, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %5 = "kir.cast"(%4) : (tensor<?xbf16>) -> tensor<?xf32>
      %6 = "kir.read"(%arg3, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %7 = "kir.cast"(%6) : (tensor<?xbf16>) -> tensor<?xf32>
      %8 = "kir.read"(%arg4, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %9 = "kir.cast"(%8) : (tensor<?xbf16>) -> tensor<?xf32>
      %10 = "kir.read"(%arg5, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %11 = "kir.cast"(%10) : (tensor<?xbf16>) -> tensor<?xf32>
      %12 = "kir.read"(%arg6, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %13 = "kir.cast"(%12) : (tensor<?xbf16>) -> tensor<?xf32>
      %14 = "kir.read"(%arg7, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %15 = "kir.cast"(%14) : (tensor<?xbf16>) -> tensor<?xf32>
      %16 = "kir.mul"(%13, %13) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %17 = "kir.sum"(%16) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %18 = "kir.mul"(%15, %15) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %19 = "kir.sum"(%18) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %20 = "kir.add"(%17, %19) : (f32, f32) -> f32
      %21 = "kir.mul"(%20, %arg26) : (f32, f32) -> f32
      %22 = "kir.add"(%21, %arg27) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      %23 = "kir.rsqrt"(%22) : (f32) -> f32
      %24 = "kir.mul"(%13, %23) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %25 = "kir.mul"(%24, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %26 = "kir.mul"(%15, %23) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %27 = "kir.mul"(%26, %7) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %28 = "kir.mul"(%25, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %29 = "kir.mul"(%27, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %30 = "kir.sub"(%28, %29) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %31 = "kir.cast"(%30) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg8, %arg28, %31) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %32 = "kir.mul"(%27, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %33 = "kir.mul"(%25, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %34 = "kir.add"(%32, %33) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %35 = "kir.cast"(%34) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg9, %arg28, %35) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %36 = "kir.read"(%arg10, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %37 = "kir.cast"(%36) : (tensor<?xbf16>) -> tensor<?xf32>
      %38 = "kir.read"(%arg11, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %39 = "kir.cast"(%38) : (tensor<?xbf16>) -> tensor<?xf32>
      %40 = "kir.mul"(%37, %37) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %41 = "kir.sum"(%40) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %42 = "kir.mul"(%39, %39) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %43 = "kir.sum"(%42) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %44 = "kir.add"(%41, %43) : (f32, f32) -> f32
      %45 = "kir.mul"(%44, %arg26) : (f32, f32) -> f32
      %46 = "kir.add"(%45, %arg27) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      %47 = "kir.rsqrt"(%46) : (f32) -> f32
      %48 = "kir.mul"(%37, %47) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %49 = "kir.mul"(%48, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %50 = "kir.mul"(%39, %47) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %51 = "kir.mul"(%50, %7) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %52 = "kir.mul"(%49, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %53 = "kir.mul"(%51, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %54 = "kir.sub"(%52, %53) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %55 = "kir.cast"(%54) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg12, %arg28, %55) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %56 = "kir.mul"(%51, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %57 = "kir.mul"(%49, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %58 = "kir.add"(%56, %57) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %59 = "kir.cast"(%58) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg13, %arg28, %59) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %60 = "kir.read"(%arg14, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %61 = "kir.cast"(%60) : (tensor<?xbf16>) -> tensor<?xf32>
      %62 = "kir.read"(%arg15, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %63 = "kir.cast"(%62) : (tensor<?xbf16>) -> tensor<?xf32>
      %64 = "kir.mul"(%61, %61) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %65 = "kir.sum"(%64) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %66 = "kir.mul"(%63, %63) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %67 = "kir.sum"(%66) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %68 = "kir.add"(%65, %67) : (f32, f32) -> f32
      %69 = "kir.mul"(%68, %arg26) : (f32, f32) -> f32
      %70 = "kir.add"(%69, %arg27) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      %71 = "kir.rsqrt"(%70) : (f32) -> f32
      %72 = "kir.mul"(%61, %71) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %73 = "kir.mul"(%72, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %74 = "kir.mul"(%63, %71) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %75 = "kir.mul"(%74, %7) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %76 = "kir.mul"(%73, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %77 = "kir.mul"(%75, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %78 = "kir.sub"(%76, %77) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %79 = "kir.cast"(%78) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg16, %arg28, %79) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %80 = "kir.mul"(%75, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %81 = "kir.mul"(%73, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %82 = "kir.add"(%80, %81) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %83 = "kir.cast"(%82) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg17, %arg28, %83) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %84 = "kir.read"(%arg18, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %85 = "kir.cast"(%84) : (tensor<?xbf16>) -> tensor<?xf32>
      %86 = "kir.read"(%arg19, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %87 = "kir.cast"(%86) : (tensor<?xbf16>) -> tensor<?xf32>
      %88 = "kir.mul"(%85, %85) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %89 = "kir.sum"(%88) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %90 = "kir.mul"(%87, %87) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %91 = "kir.sum"(%90) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %92 = "kir.add"(%89, %91) : (f32, f32) -> f32
      %93 = "kir.mul"(%92, %arg26) : (f32, f32) -> f32
      %94 = "kir.add"(%93, %arg27) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      %95 = "kir.rsqrt"(%94) : (f32) -> f32
      %96 = "kir.mul"(%85, %95) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %97 = "kir.mul"(%96, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %98 = "kir.mul"(%87, %95) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %99 = "kir.mul"(%98, %7) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %100 = "kir.mul"(%97, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %101 = "kir.mul"(%99, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %102 = "kir.sub"(%100, %101) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %103 = "kir.cast"(%102) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg20, %arg28, %103) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %104 = "kir.mul"(%99, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %105 = "kir.mul"(%97, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %106 = "kir.add"(%104, %105) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %107 = "kir.cast"(%106) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg21, %arg28, %107) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %108 = "kir.read"(%arg22, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %109 = "kir.cast"(%108) : (tensor<?xbf16>) -> tensor<?xf32>
      %110 = "kir.read"(%arg23, %arg28) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index) -> tensor<?xbf16>
      %111 = "kir.cast"(%110) : (tensor<?xbf16>) -> tensor<?xf32>
      %112 = "kir.mul"(%109, %109) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %113 = "kir.sum"(%112) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %114 = "kir.mul"(%111, %111) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %115 = "kir.sum"(%114) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %116 = "kir.add"(%113, %115) : (f32, f32) -> f32
      %117 = "kir.mul"(%116, %arg26) : (f32, f32) -> f32
      %118 = "kir.add"(%117, %arg27) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      %119 = "kir.rsqrt"(%118) : (f32) -> f32
      %120 = "kir.mul"(%109, %119) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %121 = "kir.mul"(%120, %9) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %122 = "kir.mul"(%111, %119) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %123 = "kir.mul"(%122, %11) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %124 = "kir.mul"(%121, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %125 = "kir.mul"(%123, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %126 = "kir.sub"(%124, %125) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %127 = "kir.cast"(%126) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg24, %arg28, %127) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      %128 = "kir.mul"(%123, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %129 = "kir.mul"(%121, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %130 = "kir.add"(%128, %129) {kir.contract_operands = array<i64: 0, 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %131 = "kir.cast"(%130) : (tensor<?xf32>) -> tensor<?xbf16>
      "kir.write"(%arg25, %arg28, %131) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, tensor<?xbf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
