module {
  func.func @int8_gemm(%arg0: memref<?x?xi8, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi8, strided<[?, ?], offset: ?>>, %arg2: memref<?xi32, strided<[?], offset: ?>>, %arg3: memref<?x?xi32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22lhs\22,\22dtype\22:\22i8\22,\22dims\22:[\22M\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22rhs\22,\22dtype\22:\22i8\22,\22dims\22:[\22K\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22bias\22,\22dtype\22:\22i32\22,\22dims\22:[\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22i32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg3) ({
      %0 = "kir.contract"(%arg0, %arg1) <{lhs_batch = -1 : i64, lhs_k = 1 : i64, rhs_batch = -1 : i64, rhs_k = 0 : i64}> : (memref<?x?xi8, strided<[?, ?], offset: ?>>, memref<?x?xi8, strided<[?, ?], offset: ?>>) -> tensor<?x?xi32>
      %1 = "kir.add_columns"(%0, %arg2) : (tensor<?x?xi32>, memref<?xi32, strided<[?], offset: ?>>) -> tensor<?x?xi32>
      "kir.publish_matrix"(%arg3, %1) : (memref<?x?xi32, strided<[?, ?], offset: ?>>, tensor<?x?xi32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xi32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
