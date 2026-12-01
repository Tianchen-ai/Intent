module {
  func.func @gemm_nt(%arg0: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf16, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22lhs\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22rhs\22,\22dtype\22:\22f16\22,\22dims\22:[\22N\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg2) ({
      %0 = "kir.contract"(%arg0, %arg1) <{lhs_batch = -1 : i64, lhs_k = 1 : i64, rhs_batch = -1 : i64, rhs_k = 1 : i64}> {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?xf16, strided<[?, ?], offset: ?>>, memref<?x?xf16, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
      %1 = "kir.convert_matrix"(%0) : (tensor<?x?xf32>) -> tensor<?x?xf16>
      "kir.publish_matrix"(%arg2, %1) : (memref<?x?xf16, strided<[?, ?], offset: ?>>, tensor<?x?xf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf16, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
