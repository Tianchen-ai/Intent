module {
  func.func @layer_norm(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?xf32, strided<[?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>, %arg3: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg4: f32, %arg5: f32) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22R\22,\22C\22],\22direction\22:\22In\22},{\22name\22:\22gain\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22offset\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22R\22,\22C\22],\22direction\22:\22Out\22},{\22name\22:\22inv_width\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22},{\22name\22:\22epsilon\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg6: index):
      %0 = "kir.read"(%arg0, %arg6) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
      %1 = "kir.sum"(%0) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %2 = "kir.mul"(%1, %arg4) : (f32, f32) -> f32
      %3 = "kir.mul"(%0, %0) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %4 = "kir.sum"(%3) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %5 = "kir.mul"(%4, %arg4) : (f32, f32) -> f32
      %6 = "kir.mul"(%2, %2) : (f32, f32) -> f32
      %7 = "kir.sub"(%5, %6) {kir.contract_operands = array<i64: 1>} : (f32, f32) -> f32
      %8 = "kir.sub"(%0, %2) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %9 = "kir.add"(%7, %arg5) : (f32, f32) -> f32
      %10 = "kir.rsqrt"(%9) : (f32) -> f32
      %11 = "kir.mul"(%8, %10) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %12 = "kir.read"(%arg1) : (memref<?xf32, strided<[?], offset: ?>>) -> tensor<?xf32>
      %13 = "kir.mul"(%11, %12) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      %14 = "kir.read"(%arg2) : (memref<?xf32, strided<[?], offset: ?>>) -> tensor<?xf32>
      %15 = "kir.add"(%13, %14) {kir.contract_operands = array<i64: 0>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      "kir.write"(%arg3, %arg6, %15) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index, tensor<?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
