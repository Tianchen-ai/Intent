module {
  func.func @index_add_accumulate(%arg0: memref<?xi32, strided<[?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22indices\22,\22dtype\22:\22i32\22,\22dims\22:[\22N\22],\22direction\22:\22In\22},{\22name\22:\22src\22,\22dtype\22:\22f32\22,\22dims\22:[\22N\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22D\22],\22direction\22:\22InOut\22}]"} {
    "kir.owner_space"(%arg2) <{axes = array<i64: 1>}> ({
    ^bb0(%arg3: index):
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %dim = memref.dim %arg1, %c0_0 : memref<?x?xf32, strided<[?, ?], offset: ?>>
      %c1 = arith.constant 1 : index
      scf.for %arg4 = %c0 to %dim step %c1 {
        %0 = memref.load %arg0[%arg4] : memref<?xi32, strided<[?], offset: ?>>
        %1 = arith.index_cast %0 : i32 to index
        %2 = memref.load %arg2[%1, %arg3] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %3 = memref.load %arg1[%arg4, %arg3] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %4 = arith.addf %2, %3 fastmath<reassoc> : f32
        memref.store %4, %arg2[%1, %arg3] : memref<?x?xf32, strided<[?, ?], offset: ?>>
      } {kir.reassociate}
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
