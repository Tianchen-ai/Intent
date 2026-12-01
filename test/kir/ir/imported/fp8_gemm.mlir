module {
  func.func @fp8_gemm(%arg0: memref<?x?x?xf8E4M3FN, strided<[?, ?, ?], offset: ?>>, %arg1: memref<?x?xi8, strided<[?, ?], offset: ?>>, %arg2: memref<?x?x?xf8E4M3FN, strided<[?, ?, ?], offset: ?>>, %arg3: memref<?x?xi8, strided<[?, ?], offset: ?>>, %arg4: memref<?x?xf32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22a\22,\22dtype\22:\22f8e4m3fn\22,\22dims\22:[\22M\22,\22G\22,32],\22direction\22:\22In\22},{\22name\22:\22sa\22,\22dtype\22:\22u8\22,\22dims\22:[\22M\22,\22G\22],\22direction\22:\22In\22},{\22name\22:\22b\22,\22dtype\22:\22f8e4m3fn\22,\22dims\22:[\22G\22,32,\22N\22],\22direction\22:\22In\22},{\22name\22:\22sb\22,\22dtype\22:\22u8\22,\22dims\22:[\22G\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg4) ({
      %0 = "kir.transpose_scale"(%arg3) : (memref<?x?xi8, strided<[?, ?], offset: ?>>) -> tensor<?x?xi8>
      %1 = "kir.scaled_contract"(%arg0, %arg1, %arg2, %0) {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?x?xf8E4M3FN, strided<[?, ?, ?], offset: ?>>, memref<?x?xi8, strided<[?, ?], offset: ?>>, memref<?x?x?xf8E4M3FN, strided<[?, ?, ?], offset: ?>>, tensor<?x?xi8>) -> tensor<?x?xf32>
      "kir.publish_matrix"(%arg4, %1) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, tensor<?x?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
