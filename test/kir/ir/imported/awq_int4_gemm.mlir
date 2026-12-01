module {
  func.func @awq_int4_gemm(%arg0: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg3: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg4: memref<?x?xf16, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22qweight\22,\22dtype\22:\22i32\22,\22dims\22:[\22K\22,\22NP\22],\22direction\22:\22In\22},{\22name\22:\22scales\22,\22dtype\22:\22f16\22,\22dims\22:[\22G\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22qzeros\22,\22dtype\22:\22i32\22,\22dims\22:[\22G\22,\22NP\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.matrix_domain"(%arg4) ({
      %0 = "kir.quant_contract"(%arg0, %arg1, %arg2, %arg3) <{format = "awq_int4"}> {fastmath = #arith.fastmath<reassoc,contract>} : (memref<?x?xf16, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>, memref<?x?xf16, strided<[?, ?], offset: ?>>, memref<?x?xi32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
      %1 = "kir.convert_matrix"(%0) : (tensor<?x?xf32>) -> tensor<?x?xf16>
      "kir.publish_matrix"(%arg4, %1) : (memref<?x?xf16, strided<[?, ?], offset: ?>>, tensor<?x?xf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf16, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
