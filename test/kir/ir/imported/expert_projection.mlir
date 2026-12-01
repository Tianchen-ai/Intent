module {
  func.func @expert_projection(%arg0: memref<?x?xbf16, strided<[?, ?], offset: ?>>, %arg1: memref<?xi32, strided<[?], offset: ?>>, %arg2: memref<?xi32, strided<[?], offset: ?>>, %arg3: memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, %arg4: memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22bf16\22,\22dims\22:[\22T\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22offsets\22,\22dtype\22:\22i32\22,\22dims\22:[\22E1\22],\22direction\22:\22In\22},{\22name\22:\22routes\22,\22dtype\22:\22i32\22,\22dims\22:[\22R\22],\22direction\22:\22In\22},{\22name\22:\22weights\22,\22dtype\22:\22bf16\22,\22dims\22:[\22E\22,\22N\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22T\22,2,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg4) ({
      %0 = "kir.contract"(%arg0, %arg3, %arg1, %arg2) <{lhs_batch = -1 : i64, lhs_k = 1 : i64, rhs_batch = 0 : i64, rhs_k = 2 : i64}> {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?xbf16, strided<[?, ?], offset: ?>>, memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, memref<?xi32, strided<[?], offset: ?>>, memref<?xi32, strided<[?], offset: ?>>) -> tensor<?x?x?xf32>
      %1 = "kir.convert_matrix"(%0) : (tensor<?x?x?xf32>) -> tensor<?x?x?xbf16>
      "kir.publish_matrix"(%arg4, %1) : (memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, tensor<?x?x?xbf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
