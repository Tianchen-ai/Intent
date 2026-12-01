module {
  func.func @transpose(%arg0: memref<?x?xf16, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf16, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f16\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f16\22,\22dims\22:[\22N\22,\22M\22],\22direction\22:\22Out\22}]"} {
    "kir.parallel"(%arg0) ({
    ^bb0(%arg2: index):
      %0 = "kir.read"(%arg0, %arg2) : (memref<?x?xf16, strided<[?, ?], offset: ?>>, index) -> tensor<?xf16>
      "kir.write"(%arg1, %arg2, %0) {axes = array<i64: 1, 0>} : (memref<?x?xf16, strided<[?, ?], offset: ?>>, index, tensor<?xf16>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf16, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
