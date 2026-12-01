module {
  func.func @group_affine_gradient(%arg0: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0)>, kir.source = 2 : i64}, %arg1: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0)>, kir.source = 3 : i64}, %arg2: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8, d2)>, kir.source = 0 : i64}, %arg3: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8, d2)>, kir.source = 1 : i64}, %arg4: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8)>, kir.owner_projection, kir.source = 4 : i64}, %arg5: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8)>, kir.owner_projection, kir.source = 5 : i64}, %arg6: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 1, d2)>, kir.source = 0 : i64}, %arg7: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 1, d2)>, kir.source = 1 : i64}, %arg8: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 1)>, kir.owner_projection, kir.source = 4 : i64}, %arg9: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 1)>, kir.owner_projection, kir.source = 5 : i64}, %arg10: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 2, d2)>, kir.source = 0 : i64}, %arg11: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 2, d2)>, kir.source = 1 : i64}, %arg12: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 2)>, kir.owner_projection, kir.source = 4 : i64}, %arg13: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 2)>, kir.owner_projection, kir.source = 5 : i64}, %arg14: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 3, d2)>, kir.source = 0 : i64}, %arg15: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 3, d2)>, kir.source = 1 : i64}, %arg16: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 3)>, kir.owner_projection, kir.source = 4 : i64}, %arg17: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 3)>, kir.owner_projection, kir.source = 5 : i64}, %arg18: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 4, d2)>, kir.source = 0 : i64}, %arg19: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 4, d2)>, kir.source = 1 : i64}, %arg20: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 4)>, kir.owner_projection, kir.source = 4 : i64}, %arg21: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 4)>, kir.owner_projection, kir.source = 5 : i64}, %arg22: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 5, d2)>, kir.source = 0 : i64}, %arg23: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 5, d2)>, kir.source = 1 : i64}, %arg24: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 5)>, kir.owner_projection, kir.source = 4 : i64}, %arg25: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 5)>, kir.owner_projection, kir.source = 5 : i64}, %arg26: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 6, d2)>, kir.source = 0 : i64}, %arg27: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 6, d2)>, kir.source = 1 : i64}, %arg28: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 6)>, kir.owner_projection, kir.source = 4 : i64}, %arg29: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 6)>, kir.owner_projection, kir.source = 5 : i64}, %arg30: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 7, d2)>, kir.source = 0 : i64}, %arg31: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d1, d0 * 8 + 7, d2)>, kir.source = 1 : i64}, %arg32: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 7)>, kir.owner_projection, kir.source = 4 : i64}, %arg33: memref<?xf16, strided<[?], offset: ?>> {kir.indexing = affine_map<(d0, d1, d2) -> (d0 * 8 + 7)>, kir.owner_projection, kir.source = 5 : i64}) attributes {kir.abi = "[{\22name\22:\22view0\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view1\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view2\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view3\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view4\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view5\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view6\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view7\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view8\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view9\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view10\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view11\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view12\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view13\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view14\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view15\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view16\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view17\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view18\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view19\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view20\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view21\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view22\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view23\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view24\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view25\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view26\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view27\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view28\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view29\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view30\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view31\22,\22direction\22:\22In\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22,\22axis1\22,\22axis2\22]},{\22name\22:\22view32\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]},{\22name\22:\22view33\22,\22direction\22:\22Out\22,\22dtype\22:\22f16\22,\22dims\22:[\22axis0\22]}]", kir.iteration = array<i64: 2, 1, 1, 0, 0, 0, 1, 0, 0, 2, 1, 0>, kir.owner_axis = 0 : i64, kir.public_abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22In\22},{\22name\22:\22dy\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22In\22},{\22name\22:\22mean\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22G\22],\22direction\22:\22In\22},{\22name\22:\22inv\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22G\22],\22direction\22:\22In\22},{\22name\22:\22dw\22,\22dtype\22:\22f16\22,\22dims\22:[\22C\22],\22direction\22:\22Out\22},{\22name\22:\22db\22,\22dtype\22:\22f16\22,\22dims\22:[\22C\22],\22direction\22:\22Out\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg34: index):
      %0 = "kir.read"(%arg0, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %1 = "kir.cast"(%0) : (tensor<?xf16>) -> tensor<?xf32>
      %2 = "kir.read"(%arg1, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %3 = "kir.cast"(%2) : (tensor<?xf16>) -> tensor<?xf32>
      %4 = "kir.read"(%arg2, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %5 = "kir.cast"(%4) : (tensor<?xf16>) -> tensor<?xf32>
      %6 = "kir.sub"(%5, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %7 = "kir.mul"(%6, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %8 = "kir.read"(%arg3, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %9 = "kir.cast"(%8) : (tensor<?xf16>) -> tensor<?xf32>
      %10 = "kir.mul"(%7, %9) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %11 = "kir.sum"(%10) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %12 = "kir.sum"(%9) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %13 = "kir.cast"(%11) : (f32) -> f16
      "kir.write_owner"(%arg4, %arg34, %13) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %14 = "kir.cast"(%12) : (f32) -> f16
      "kir.write_owner"(%arg5, %arg34, %14) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %15 = "kir.read"(%arg6, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %16 = "kir.cast"(%15) : (tensor<?xf16>) -> tensor<?xf32>
      %17 = "kir.sub"(%16, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %18 = "kir.mul"(%17, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %19 = "kir.read"(%arg7, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %20 = "kir.cast"(%19) : (tensor<?xf16>) -> tensor<?xf32>
      %21 = "kir.mul"(%18, %20) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %22 = "kir.sum"(%21) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %23 = "kir.sum"(%20) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %24 = "kir.cast"(%22) : (f32) -> f16
      "kir.write_owner"(%arg8, %arg34, %24) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %25 = "kir.cast"(%23) : (f32) -> f16
      "kir.write_owner"(%arg9, %arg34, %25) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %26 = "kir.read"(%arg10, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %27 = "kir.cast"(%26) : (tensor<?xf16>) -> tensor<?xf32>
      %28 = "kir.sub"(%27, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %29 = "kir.mul"(%28, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %30 = "kir.read"(%arg11, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %31 = "kir.cast"(%30) : (tensor<?xf16>) -> tensor<?xf32>
      %32 = "kir.mul"(%29, %31) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %33 = "kir.sum"(%32) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %34 = "kir.sum"(%31) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %35 = "kir.cast"(%33) : (f32) -> f16
      "kir.write_owner"(%arg12, %arg34, %35) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %36 = "kir.cast"(%34) : (f32) -> f16
      "kir.write_owner"(%arg13, %arg34, %36) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %37 = "kir.read"(%arg14, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %38 = "kir.cast"(%37) : (tensor<?xf16>) -> tensor<?xf32>
      %39 = "kir.sub"(%38, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %40 = "kir.mul"(%39, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %41 = "kir.read"(%arg15, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %42 = "kir.cast"(%41) : (tensor<?xf16>) -> tensor<?xf32>
      %43 = "kir.mul"(%40, %42) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %44 = "kir.sum"(%43) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %45 = "kir.sum"(%42) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %46 = "kir.cast"(%44) : (f32) -> f16
      "kir.write_owner"(%arg16, %arg34, %46) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %47 = "kir.cast"(%45) : (f32) -> f16
      "kir.write_owner"(%arg17, %arg34, %47) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %48 = "kir.read"(%arg18, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %49 = "kir.cast"(%48) : (tensor<?xf16>) -> tensor<?xf32>
      %50 = "kir.sub"(%49, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %51 = "kir.mul"(%50, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %52 = "kir.read"(%arg19, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %53 = "kir.cast"(%52) : (tensor<?xf16>) -> tensor<?xf32>
      %54 = "kir.mul"(%51, %53) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %55 = "kir.sum"(%54) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %56 = "kir.sum"(%53) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %57 = "kir.cast"(%55) : (f32) -> f16
      "kir.write_owner"(%arg20, %arg34, %57) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %58 = "kir.cast"(%56) : (f32) -> f16
      "kir.write_owner"(%arg21, %arg34, %58) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %59 = "kir.read"(%arg22, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %60 = "kir.cast"(%59) : (tensor<?xf16>) -> tensor<?xf32>
      %61 = "kir.sub"(%60, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %62 = "kir.mul"(%61, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %63 = "kir.read"(%arg23, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %64 = "kir.cast"(%63) : (tensor<?xf16>) -> tensor<?xf32>
      %65 = "kir.mul"(%62, %64) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %66 = "kir.sum"(%65) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %67 = "kir.sum"(%64) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %68 = "kir.cast"(%66) : (f32) -> f16
      "kir.write_owner"(%arg24, %arg34, %68) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %69 = "kir.cast"(%67) : (f32) -> f16
      "kir.write_owner"(%arg25, %arg34, %69) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %70 = "kir.read"(%arg26, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %71 = "kir.cast"(%70) : (tensor<?xf16>) -> tensor<?xf32>
      %72 = "kir.sub"(%71, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %73 = "kir.mul"(%72, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %74 = "kir.read"(%arg27, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %75 = "kir.cast"(%74) : (tensor<?xf16>) -> tensor<?xf32>
      %76 = "kir.mul"(%73, %75) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %77 = "kir.sum"(%76) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %78 = "kir.sum"(%75) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %79 = "kir.cast"(%77) : (f32) -> f16
      "kir.write_owner"(%arg28, %arg34, %79) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %80 = "kir.cast"(%78) : (f32) -> f16
      "kir.write_owner"(%arg29, %arg34, %80) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %81 = "kir.read"(%arg30, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %82 = "kir.cast"(%81) : (tensor<?xf16>) -> tensor<?xf32>
      %83 = "kir.sub"(%82, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %84 = "kir.mul"(%83, %3) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %85 = "kir.read"(%arg31, %arg34) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %86 = "kir.cast"(%85) : (tensor<?xf16>) -> tensor<?xf32>
      %87 = "kir.mul"(%84, %86) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %88 = "kir.sum"(%87) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %89 = "kir.sum"(%86) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %90 = "kir.cast"(%88) : (f32) -> f16
      "kir.write_owner"(%arg32, %arg34, %90) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      %91 = "kir.cast"(%89) : (f32) -> f16
      "kir.write_owner"(%arg33, %arg34, %91) : (memref<?xf16, strided<[?], offset: ?>>, index, f16) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
