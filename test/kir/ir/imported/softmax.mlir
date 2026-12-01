module {
  func.func @softmax(%arg0: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf16, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg2: index):
      %0 = "kir.read"(%arg0, %arg2) : (memref<?x?xf16, strided<[?, ?], offset: ?>>, index) -> tensor<?xf16>
      %1 = "kir.cast"(%0) : (tensor<?xf16>) -> tensor<?xf32>
      %2 = "kir.max_num"(%1) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %3 = "kir.sub"(%1, %2) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %4 = "kir.exp"(%3) : (tensor<?xf32>) -> tensor<?xf32>
      %5 = "kir.sum"(%4) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
      %6 = "kir.div"(%4, %5) : (tensor<?xf32>, f32) -> tensor<?xf32>
      %7 = "kir.cast"(%6) : (tensor<?xf32>) -> tensor<?xf16>
      "kir.write"(%arg1, %arg2, %7) : (memref<?x?xf16, strided<[?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf16, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
