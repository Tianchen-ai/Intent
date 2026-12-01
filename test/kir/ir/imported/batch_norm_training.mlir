module {
  func.func @batch_norm_training(%arg0: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, %arg1: memref<?xf32, strided<[?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>, %arg4: memref<?xf32, strided<[?], offset: ?>>, %arg5: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, %arg6: memref<?xf32, strided<[?], offset: ?>>, %arg7: memref<?xf32, strided<[?], offset: ?>>, %arg8: f32, %arg9: f32) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22In\22},{\22name\22:\22weight\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22bias\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22moving_mean\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22InOut\22},{\22name\22:\22moving_var\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22InOut\22},{\22name\22:\22y\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22C\22,\22S\22],\22direction\22:\22Out\22},{\22name\22:\22mean\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22Out\22},{\22name\22:\22inv_std\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22Out\22},{\22name\22:\22epsilon\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22},{\22name\22:\22momentum\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.owner_axis = 1 : i64} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg10: index):
      %0 = "kir.read"(%arg0, %arg10) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index) -> tensor<?xf16>
      %1 = "kir.cast"(%0) : (tensor<?xf16>) -> tensor<?xf32>
      %2 = "kir.welford"(%1) : (tensor<?xf32>) -> tuple<i32, f32, f32>
      %3 = "kir.field"(%2) <{position = 0 : i64}> : (tuple<i32, f32, f32>) -> i32
      %4 = "kir.field"(%2) <{position = 1 : i64}> : (tuple<i32, f32, f32>) -> f32
      %5 = "kir.field"(%2) <{position = 2 : i64}> : (tuple<i32, f32, f32>) -> f32
      %6 = "kir.cast"(%3) : (i32) -> f32
      %7 = "kir.div"(%5, %6) : (f32, f32) -> f32
      %8 = "kir.add"(%7, %arg8) : (f32, f32) -> f32
      %9 = "kir.rsqrt"(%8) : (f32) -> f32
      %10 = "kir.read_owner"(%arg3, %arg10) : (memref<?xf32, strided<[?], offset: ?>>, index) -> f32
      %11 = "kir.read_owner"(%arg4, %arg10) : (memref<?xf32, strided<[?], offset: ?>>, index) -> f32
      %12 = "kir.read_owner"(%arg1, %arg10) : (memref<?xf32, strided<[?], offset: ?>>, index) -> f32
      %13 = "kir.read_owner"(%arg2, %arg10) : (memref<?xf32, strided<[?], offset: ?>>, index) -> f32
      %14 = "kir.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %15 = "kir.sub"(%14, %arg9) : (f32, f32) -> f32
      %16 = "kir.mul"(%15, %10) : (f32, f32) -> f32
      %17 = "kir.mul"(%arg9, %4) : (f32, f32) -> f32
      %18 = "kir.add"(%16, %17) {kir.contract_operands = array<i64: 0, 1>} : (f32, f32) -> f32
      "kir.write_owner"(%arg3, %arg10, %18) : (memref<?xf32, strided<[?], offset: ?>>, index, f32) -> ()
      %19 = "kir.sub"(%14, %arg9) : (f32, f32) -> f32
      %20 = "kir.mul"(%19, %11) : (f32, f32) -> f32
      %21 = "kir.mul"(%arg9, %7) : (f32, f32) -> f32
      %22 = "kir.mul"(%21, %6) : (f32, f32) -> f32
      %23 = "kir.sub"(%6, %14) : (f32, f32) -> f32
      %24 = "kir.div"(%22, %23) : (f32, f32) -> f32
      %25 = "kir.add"(%20, %24) {kir.contract_operands = array<i64: 0>} : (f32, f32) -> f32
      "kir.write_owner"(%arg4, %arg10, %25) : (memref<?xf32, strided<[?], offset: ?>>, index, f32) -> ()
      %26 = "kir.sub"(%1, %4) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %27 = "kir.mul"(%26, %9) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %28 = "kir.mul"(%27, %12) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %29 = "kir.add"(%28, %13) {kir.contract_operands = array<i64: 0>} : (tensor<?xf32>, f32) -> tensor<?xf32>
      %30 = "kir.cast"(%29) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg5, %arg10, %30) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      "kir.write_owner"(%arg6, %arg10, %4) : (memref<?xf32, strided<[?], offset: ?>>, index, f32) -> ()
      "kir.write_owner"(%arg7, %arg10, %9) : (memref<?xf32, strided<[?], offset: ?>>, index, f32) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
