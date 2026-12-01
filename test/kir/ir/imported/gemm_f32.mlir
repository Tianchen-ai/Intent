module {
  func.func @gemm_f32(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22lhs\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22rhs\22,\22dtype\22:\22f32\22,\22dims\22:[\22K\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg2) ({
      %0 = "kir.contract"(%arg0, %arg1) <{lhs_batch = -1 : i64, lhs_k = 1 : i64, rhs_batch = -1 : i64, rhs_k = 0 : i64}> {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?xf32, strided<[?, ?], offset: ?>>, memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
      "kir.publish_matrix"(%arg2, %0) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, tensor<?x?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
