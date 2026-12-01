module {
  func.func @q4_projection(%arg0: memref<?x?x?xi8, strided<[?, ?, ?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22records\22,\22dtype\22:\22u8\22,\22dims\22:[\22N\22,\22G\22,144],\22direction\22:\22In\22},{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22G\22,256],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg2) ({
      %0 = "kir.quantize_q8k"(%arg1) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x292xi8>
      %1 = "kir.q4k_dot"(%arg0, %0) {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?x?xi8, strided<[?, ?, ?], offset: ?>>, tensor<?x292xi8>) -> tensor<?xf32>
      "kir.publish_matrix"(%arg2, %1) : (memref<?xf32, strided<[?], offset: ?>>, tensor<?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?xf32, strided<[?], offset: ?>>) -> ()
    return
  }
}
