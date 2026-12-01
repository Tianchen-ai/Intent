module {
  func.func @group_input_gradient(%arg0: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1)>, kir.source = 3 : i64}, %arg1: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1)>, kir.source = 4 : i64}, %arg2: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8, d2)>, kir.source = 0 : i64}, %arg3: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8, d2)>, kir.source = 1 : i64}, %arg4: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8)>, kir.source = 2 : i64}, %arg5: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 1, d2)>, kir.source = 0 : i64}, %arg6: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 1, d2)>, kir.source = 1 : i64}, %arg7: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 1)>, kir.source = 2 : i64}, %arg8: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 2, d2)>, kir.source = 0 : i64}, %arg9: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 2, d2)>, kir.source = 1 : i64}, %arg10: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 2)>, kir.source = 2 : i64}, %arg11: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 3, d2)>, kir.source = 0 : i64}, %arg12: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 3, d2)>, kir.source = 1 : i64}, %arg13: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 3)>, kir.source = 2 : i64}, %arg14: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 4, d2)>, kir.source = 0 : i64}, %arg15: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 4, d2)>, kir.source = 1 : i64}, %arg16: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 4)>, kir.source = 2 : i64}, %arg17: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 5, d2)>, kir.source = 0 : i64}, %arg18: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 5, d2)>, kir.source = 1 : i64}, %arg19: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 5)>, kir.source = 2 : i64}, %arg20: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 6, d2)>, kir.source = 0 : i64}, %arg21: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 6, d2)>, kir.source = 1 : i64}, %arg22: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 6)>, kir.source = 2 : i64}, %arg23: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 7, d2)>, kir.source = 0 : i64}, %arg24: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 7, d2)>, kir.source = 1 : i64}, %arg25: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1 * 8 + 7)>, kir.source = 2 : i64}, %arg26: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8, d2)>, kir.source = 5 : i64}, %arg27: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 1, d2)>, kir.source = 5 : i64}, %arg28: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 2, d2)>, kir.source = 5 : i64}, %arg29: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 3, d2)>, kir.source = 5 : i64}, %arg30: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 4, d2)>, kir.source = 5 : i64}, %arg31: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 5, d2)>, kir.source = 5 : i64}, %arg32: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 6, d2)>, kir.source = 5 : i64}, %arg33: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0, d1 * 8 + 7, d2)>, kir.source = 5 : i64}, %arg34: f32 {kir.source = 6 : i64}) attributes {kir.abi = "[{\22name\22:\22view0\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view1\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view2\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view3\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view4\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view5\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view6\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view7\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view8\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view9\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view10\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view11\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view12\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view13\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view14\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view15\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view16\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view17\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view18\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view19\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view20\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view21\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view22\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view23\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view24\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view25\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view26\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view27\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view28\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view29\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view30\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view31\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view32\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view33\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22inv_count\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.iteration = array<i64: 0, 0, 1, 0, 3, 1, 1, 0, 0, 2, 1, 0>, kir.public_abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22In\22},{\22name\22:\22dy\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22In\22},{\22name\22:\22gain\22,\22dtype\22:\22f16\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22mean\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22G\22],\22direction\22:\22In\22},{\22name\22:\22inv\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22G\22],\22direction\22:\22In\22},{\22name\22:\22dx\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22Out\22},{\22name\22:\22inv_count\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg35: index):
      %0 = "kir.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %1 = "kir.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %2 = "kir.read"(%arg0, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %3 = "kir.cast"(%2) : (tensor<?xf16>) -> tensor<?xf32>
      %4 = "kir.read"(%arg1, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %5 = "kir.cast"(%4) : (tensor<?xf16>) -> tensor<?xf32>
      %6 = "kir.read"(%arg2, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %7 = "kir.cast"(%6) : (tensor<?xf16>) -> tensor<?xf32>
      %8 = "kir.sub"(%7, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %9 = "kir.mul"(%8, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %10 = "kir.read"(%arg3, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %11 = "kir.cast"(%10) : (tensor<?xf16>) -> tensor<?xf32>
      %12 = "kir.read"(%arg4, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %13 = "kir.cast"(%12) : (tensor<?xf16>) -> tensor<?xf32>
      %14 = "kir.mul"(%11, %13) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %15 = "kir.sum"(%14) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %16 = "kir.add"(%0, %15) : (f32, f32) -> f32
      %17 = "kir.mul"(%9, %14) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %18 = "kir.sum"(%17) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %19 = "kir.add"(%1, %18) : (f32, f32) -> f32
      %20 = "kir.read"(%arg5, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %21 = "kir.cast"(%20) : (tensor<?xf16>) -> tensor<?xf32>
      %22 = "kir.sub"(%21, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %23 = "kir.mul"(%22, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %24 = "kir.read"(%arg6, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %25 = "kir.cast"(%24) : (tensor<?xf16>) -> tensor<?xf32>
      %26 = "kir.read"(%arg7, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %27 = "kir.cast"(%26) : (tensor<?xf16>) -> tensor<?xf32>
      %28 = "kir.mul"(%25, %27) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %29 = "kir.sum"(%28) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %30 = "kir.add"(%16, %29) : (f32, f32) -> f32
      %31 = "kir.mul"(%23, %28) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %32 = "kir.sum"(%31) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %33 = "kir.add"(%19, %32) : (f32, f32) -> f32
      %34 = "kir.read"(%arg8, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %35 = "kir.cast"(%34) : (tensor<?xf16>) -> tensor<?xf32>
      %36 = "kir.sub"(%35, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %37 = "kir.mul"(%36, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %38 = "kir.read"(%arg9, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %39 = "kir.cast"(%38) : (tensor<?xf16>) -> tensor<?xf32>
      %40 = "kir.read"(%arg10, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %41 = "kir.cast"(%40) : (tensor<?xf16>) -> tensor<?xf32>
      %42 = "kir.mul"(%39, %41) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %43 = "kir.sum"(%42) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %44 = "kir.add"(%30, %43) : (f32, f32) -> f32
      %45 = "kir.mul"(%37, %42) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %46 = "kir.sum"(%45) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %47 = "kir.add"(%33, %46) : (f32, f32) -> f32
      %48 = "kir.read"(%arg11, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %49 = "kir.cast"(%48) : (tensor<?xf16>) -> tensor<?xf32>
      %50 = "kir.sub"(%49, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %51 = "kir.mul"(%50, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %52 = "kir.read"(%arg12, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %53 = "kir.cast"(%52) : (tensor<?xf16>) -> tensor<?xf32>
      %54 = "kir.read"(%arg13, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %55 = "kir.cast"(%54) : (tensor<?xf16>) -> tensor<?xf32>
      %56 = "kir.mul"(%53, %55) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %57 = "kir.sum"(%56) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %58 = "kir.add"(%44, %57) : (f32, f32) -> f32
      %59 = "kir.mul"(%51, %56) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %60 = "kir.sum"(%59) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %61 = "kir.add"(%47, %60) : (f32, f32) -> f32
      %62 = "kir.read"(%arg14, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %63 = "kir.cast"(%62) : (tensor<?xf16>) -> tensor<?xf32>
      %64 = "kir.sub"(%63, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %65 = "kir.mul"(%64, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %66 = "kir.read"(%arg15, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %67 = "kir.cast"(%66) : (tensor<?xf16>) -> tensor<?xf32>
      %68 = "kir.read"(%arg16, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %69 = "kir.cast"(%68) : (tensor<?xf16>) -> tensor<?xf32>
      %70 = "kir.mul"(%67, %69) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %71 = "kir.sum"(%70) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %72 = "kir.add"(%58, %71) : (f32, f32) -> f32
      %73 = "kir.mul"(%65, %70) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %74 = "kir.sum"(%73) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %75 = "kir.add"(%61, %74) : (f32, f32) -> f32
      %76 = "kir.read"(%arg17, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %77 = "kir.cast"(%76) : (tensor<?xf16>) -> tensor<?xf32>
      %78 = "kir.sub"(%77, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %79 = "kir.mul"(%78, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %80 = "kir.read"(%arg18, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %81 = "kir.cast"(%80) : (tensor<?xf16>) -> tensor<?xf32>
      %82 = "kir.read"(%arg19, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %83 = "kir.cast"(%82) : (tensor<?xf16>) -> tensor<?xf32>
      %84 = "kir.mul"(%81, %83) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %85 = "kir.sum"(%84) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %86 = "kir.add"(%72, %85) : (f32, f32) -> f32
      %87 = "kir.mul"(%79, %84) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %88 = "kir.sum"(%87) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %89 = "kir.add"(%75, %88) : (f32, f32) -> f32
      %90 = "kir.read"(%arg20, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %91 = "kir.cast"(%90) : (tensor<?xf16>) -> tensor<?xf32>
      %92 = "kir.sub"(%91, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %93 = "kir.mul"(%92, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %94 = "kir.read"(%arg21, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %95 = "kir.cast"(%94) : (tensor<?xf16>) -> tensor<?xf32>
      %96 = "kir.read"(%arg22, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %97 = "kir.cast"(%96) : (tensor<?xf16>) -> tensor<?xf32>
      %98 = "kir.mul"(%95, %97) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %99 = "kir.sum"(%98) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %100 = "kir.add"(%86, %99) : (f32, f32) -> f32
      %101 = "kir.mul"(%93, %98) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %102 = "kir.sum"(%101) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %103 = "kir.add"(%89, %102) : (f32, f32) -> f32
      %104 = "kir.read"(%arg23, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %105 = "kir.cast"(%104) : (tensor<?xf16>) -> tensor<?xf32>
      %106 = "kir.sub"(%105, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %107 = "kir.mul"(%106, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %108 = "kir.read"(%arg24, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %109 = "kir.cast"(%108) : (tensor<?xf16>) -> tensor<?xf32>
      %110 = "kir.read"(%arg25, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %111 = "kir.cast"(%110) : (tensor<?xf16>) -> tensor<?xf32>
      %112 = "kir.mul"(%109, %111) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %113 = "kir.sum"(%112) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %114 = "kir.add"(%100, %113) : (f32, f32) -> f32
      %115 = "kir.mul"(%107, %112) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %116 = "kir.sum"(%115) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %117 = "kir.add"(%103, %116) : (f32, f32) -> f32
      %118 = "kir.read"(%arg2, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %119 = "kir.cast"(%118) : (tensor<?xf16>) -> tensor<?xf32>
      %120 = "kir.sub"(%119, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %121 = "kir.mul"(%120, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %122 = "kir.read"(%arg3, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %123 = "kir.cast"(%122) : (tensor<?xf16>) -> tensor<?xf32>
      %124 = "kir.read"(%arg4, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %125 = "kir.cast"(%124) : (tensor<?xf16>) -> tensor<?xf32>
      %126 = "kir.mul"(%123, %125) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %127 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %128 = "kir.sub"(%126, %127) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %129 = "kir.mul"(%121, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %130 = "kir.mul"(%129, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %131 = "kir.sub"(%128, %130) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %132 = "kir.mul"(%5, %131) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %133 = "kir.cast"(%132) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg26, %arg35, %133) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %134 = "kir.read"(%arg5, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %135 = "kir.cast"(%134) : (tensor<?xf16>) -> tensor<?xf32>
      %136 = "kir.sub"(%135, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %137 = "kir.mul"(%136, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %138 = "kir.read"(%arg6, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %139 = "kir.cast"(%138) : (tensor<?xf16>) -> tensor<?xf32>
      %140 = "kir.read"(%arg7, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %141 = "kir.cast"(%140) : (tensor<?xf16>) -> tensor<?xf32>
      %142 = "kir.mul"(%139, %141) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %143 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %144 = "kir.sub"(%142, %143) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %145 = "kir.mul"(%137, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %146 = "kir.mul"(%145, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %147 = "kir.sub"(%144, %146) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %148 = "kir.mul"(%5, %147) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %149 = "kir.cast"(%148) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg27, %arg35, %149) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %150 = "kir.read"(%arg8, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %151 = "kir.cast"(%150) : (tensor<?xf16>) -> tensor<?xf32>
      %152 = "kir.sub"(%151, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %153 = "kir.mul"(%152, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %154 = "kir.read"(%arg9, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %155 = "kir.cast"(%154) : (tensor<?xf16>) -> tensor<?xf32>
      %156 = "kir.read"(%arg10, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %157 = "kir.cast"(%156) : (tensor<?xf16>) -> tensor<?xf32>
      %158 = "kir.mul"(%155, %157) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %159 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %160 = "kir.sub"(%158, %159) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %161 = "kir.mul"(%153, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %162 = "kir.mul"(%161, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %163 = "kir.sub"(%160, %162) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %164 = "kir.mul"(%5, %163) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %165 = "kir.cast"(%164) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg28, %arg35, %165) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %166 = "kir.read"(%arg11, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %167 = "kir.cast"(%166) : (tensor<?xf16>) -> tensor<?xf32>
      %168 = "kir.sub"(%167, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %169 = "kir.mul"(%168, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %170 = "kir.read"(%arg12, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %171 = "kir.cast"(%170) : (tensor<?xf16>) -> tensor<?xf32>
      %172 = "kir.read"(%arg13, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %173 = "kir.cast"(%172) : (tensor<?xf16>) -> tensor<?xf32>
      %174 = "kir.mul"(%171, %173) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %175 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %176 = "kir.sub"(%174, %175) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %177 = "kir.mul"(%169, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %178 = "kir.mul"(%177, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %179 = "kir.sub"(%176, %178) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %180 = "kir.mul"(%5, %179) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %181 = "kir.cast"(%180) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg29, %arg35, %181) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %182 = "kir.read"(%arg14, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %183 = "kir.cast"(%182) : (tensor<?xf16>) -> tensor<?xf32>
      %184 = "kir.sub"(%183, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %185 = "kir.mul"(%184, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %186 = "kir.read"(%arg15, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %187 = "kir.cast"(%186) : (tensor<?xf16>) -> tensor<?xf32>
      %188 = "kir.read"(%arg16, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %189 = "kir.cast"(%188) : (tensor<?xf16>) -> tensor<?xf32>
      %190 = "kir.mul"(%187, %189) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %191 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %192 = "kir.sub"(%190, %191) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %193 = "kir.mul"(%185, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %194 = "kir.mul"(%193, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %195 = "kir.sub"(%192, %194) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %196 = "kir.mul"(%5, %195) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %197 = "kir.cast"(%196) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg30, %arg35, %197) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %198 = "kir.read"(%arg17, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %199 = "kir.cast"(%198) : (tensor<?xf16>) -> tensor<?xf32>
      %200 = "kir.sub"(%199, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %201 = "kir.mul"(%200, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %202 = "kir.read"(%arg18, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %203 = "kir.cast"(%202) : (tensor<?xf16>) -> tensor<?xf32>
      %204 = "kir.read"(%arg19, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %205 = "kir.cast"(%204) : (tensor<?xf16>) -> tensor<?xf32>
      %206 = "kir.mul"(%203, %205) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %207 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %208 = "kir.sub"(%206, %207) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %209 = "kir.mul"(%201, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %210 = "kir.mul"(%209, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %211 = "kir.sub"(%208, %210) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %212 = "kir.mul"(%5, %211) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %213 = "kir.cast"(%212) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg31, %arg35, %213) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %214 = "kir.read"(%arg20, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %215 = "kir.cast"(%214) : (tensor<?xf16>) -> tensor<?xf32>
      %216 = "kir.sub"(%215, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %217 = "kir.mul"(%216, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %218 = "kir.read"(%arg21, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %219 = "kir.cast"(%218) : (tensor<?xf16>) -> tensor<?xf32>
      %220 = "kir.read"(%arg22, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %221 = "kir.cast"(%220) : (tensor<?xf16>) -> tensor<?xf32>
      %222 = "kir.mul"(%219, %221) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %223 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %224 = "kir.sub"(%222, %223) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %225 = "kir.mul"(%217, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %226 = "kir.mul"(%225, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %227 = "kir.sub"(%224, %226) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %228 = "kir.mul"(%5, %227) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %229 = "kir.cast"(%228) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg32, %arg35, %229) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      %230 = "kir.read"(%arg23, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %231 = "kir.cast"(%230) : (tensor<?xf16>) -> tensor<?xf32>
      %232 = "kir.sub"(%231, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %233 = "kir.mul"(%232, %5) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %234 = "kir.read"(%arg24, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %235 = "kir.cast"(%234) : (tensor<?xf16>) -> tensor<?xf32>
      %236 = "kir.read"(%arg25, %arg35) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %237 = "kir.cast"(%236) : (tensor<?xf16>) -> tensor<?xf32>
      %238 = "kir.mul"(%235, %237) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %239 = "kir.mul"(%114, %arg34) : (f32, f32) -> f32
      %240 = "kir.sub"(%238, %239) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %241 = "kir.mul"(%233, %117) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %242 = "kir.mul"(%241, %arg34) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %243 = "kir.sub"(%240, %242) {kir.contract_operands = array<i64: 1>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %244 = "kir.mul"(%5, %243) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %245 = "kir.cast"(%244) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg33, %arg35, %245) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
