module {
  func.func @fdiv_ftz(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg3: index):
      %0 = "kir.read"(%arg0, %arg3) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
      %1 = "kir.read"(%arg1, %arg3) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
      %2 = "kir.div"(%0, %1) {"denormal-fp-math" = "preserve-sign", fastmath = #arith.fastmath<arcp,afn>} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
      "kir.write"(%arg2, %arg3, %2) : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index, tensor<?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
